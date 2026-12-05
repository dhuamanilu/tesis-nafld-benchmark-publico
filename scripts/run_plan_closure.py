from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil
import torch
import yaml

matplotlib.use("Agg")

from nafld_benchmark.calibration import IMAGE_MEAN, SCORE_MEAN
from nafld_benchmark.closure import DEEP_CANDIDATES, run_classical_closure, run_deep_closure
from nafld_benchmark.deep import UltrasoundDataset
from nafld_benchmark.classical import _raw_scores
from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.measurement import ResourceMeasurement
from nafld_benchmark.plots import save_evaluation_figures
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import (
    append_markdown_log, append_registry, array_sha256, environment_snapshot,
    file_sha256, git_revision, next_experiment_id, write_json,
)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiments/cache/byra_sector_v1"
PRETRAINING_CONFIG = "configs/byra_plan_pretraining.yaml"
LIMA = timezone(timedelta(hours=-5))


def validate_config(config: dict) -> None:
    if config.get("protocol_version") != "plan_closure_v1":
        raise ValueError("A versioned closure configuration is required")
    if config["experiment"]["dataset"] != "byra_2018":
        raise ValueError("This runner only supports the approved Byra cohort")
    if config["split"]["outer_folds"] != 5 or config["split"]["inner_folds"] != 3:
        raise ValueError("The approved full cohort design is 5x3")
    if config["data"]["preprocessing_version"] != "byra_sector_v1":
        raise ValueError("Unexpected preprocessing version")
    if (config["data"]["image_size"] != 224 or config["data"]["drop_exact_duplicates"]
            or config["data"]["patient_weighting"] != "uniform"):
        raise ValueError("The approved image and patient policy was changed")
    features = config["features"]
    if (features["variance_threshold"] != 0 or features["scaling"] != "svm_only"
            or features["imputation"] != "training_median_if_missing"):
        raise ValueError("The approved feature policy was changed")
    calibration = config["calibration"]
    if (calibration["primary"], calibration["aggregation"], calibration["historical_sensitivity"]) != (
        "sigmoid", IMAGE_MEAN, SCORE_MEAN
    ):
        raise ValueError("The approved primary calibration policy was changed")
    if not calibration["isotonic_sensitivity"]:
        raise ValueError("The approved exploratory sensitivity must be explicit")
    candidates = config["deep_models"]["candidates"]
    if len(candidates) != 4:
        raise ValueError("The approved grid contains four candidates")
    for candidate, expected in zip(candidates, DEEP_CANDIDATES):
        if set(candidate) != {"head_lr", "finetune_lr", "weight_decay"}:
            raise ValueError("Incomplete optimizer candidate")
        values = list(candidate.values())
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Invalid optimizer candidate")
        if any(not np.isclose(candidate[k], expected[k], rtol=0, atol=1e-15) for k in expected):
            raise ValueError("The approved optimizer grid was changed")
    deep = config["deep_models"]
    if [deep[k] for k in ["batch_size", "max_epochs_head", "max_epochs_finetune",
                          "early_stopping_patience"]] != [32, 3, 7, 3]:
        raise ValueError("The approved training budget was changed")
    if (config["cost"]["warmup"], config["cost"]["repeats"], config["cost"]["batch_sizes"]) != (8, 30, [1, 32]):
        raise ValueError("The approved timing configuration was changed")
    if config["uncertainty"]["bootstrap_replicates"] < 1:
        raise ValueError("Bootstrap count must be positive")


def load_encoder(name: str, path: Path | None = None) -> dict:
    config = yaml.safe_load((path or ROOT / PRETRAINING_CONFIG).read_text(encoding="utf-8"))
    if config.get("protocol_version") != "plan_closure_v1" or config.get("architecture") != "resnet18":
        raise ValueError("Unexpected pretraining configuration")
    if name not in config["encoders"]:
        raise ValueError(f"Unknown encoder: {name}")
    entry = config["encoders"][name]
    if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) or not entry["checkpoint"].startswith("experiments/cache/"):
        raise ValueError("Encoder entries need a cache path and a SHA-256")
    return {key: entry[key] for key in ("label", "checkpoint", "sha256", "source_experiment")}


def require_committed_code(root: Path) -> None:
    paths = ["src", "scripts", "tests", "configs", "requirements-benchmark.txt",
             "requirements-lock.txt", "requirements-closure-cpu.txt"]
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *paths], cwd=root, text=True
    )
    if changes.strip():
        raise RuntimeError("Commit the reviewed implementation and configuration before an experiment")


def read_cached_inputs(config: dict, feature: str | None, cache: Path | None = None):
    cache = CACHE if cache is None else cache
    manifest_path = cache / "manifest.csv"
    content = manifest_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if sha256(content.encode("utf-8")).hexdigest() != config["data"]["manifest_sha256_lf"]:
        raise ValueError("Cached manifest hash mismatch")
    metadata = pd.read_csv(manifest_path)
    splits = pd.read_csv(cache / "splits.csv")
    if split_hash(splits) != config["split"]["expected_hash"]:
        raise ValueError("Outer split hash mismatch")
    expected = config["data"]["cache_fingerprints"]
    with np.load(cache / "preprocessed.npz") as arrays:
        images, masks = arrays["images"], arrays["masks"]
    for name, values in [("images", images), ("masks", masks)]:
        if array_sha256(values) != expected[name]:
            raise ValueError(f"Cached {name} hash mismatch")
    if len(metadata) != 550 or metadata.patient_id.nunique() != 55:
        raise ValueError("Unexpected cohort counts")
    features, names = None, []
    if feature:
        cached = joblib.load(cache / f"features_{feature}.joblib")
        features, names = cached["values"], cached["names"]
        if array_sha256(features) != expected["features"][feature]:
            raise ValueError("Feature cache hash mismatch")
        if len(names) != features.shape[1] or len(set(names)) != len(names):
            raise ValueError("Invalid feature names")
    return images, features, names, metadata, splits


def write_tables(tables: dict[str, pd.DataFrame], output: Path):
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")


def _profile(function, cuda: bool, warmup: int, repeats: int):
    for _ in range(warmup):
        function()
    values = []
    with ResourceMeasurement(cuda=cuda) as measured:
        for _ in range(repeats):
            if cuda:
                torch.cuda.synchronize()
            started = time.perf_counter()
            function()
            if cuda:
                torch.cuda.synchronize()
            values.append((time.perf_counter() - started) * 1000)
    return {**measured.result, "latency_batch_ms_median": float(np.median(values)),
            "latency_batch_ms_p95": float(np.percentile(values, 95)), "repeats": repeats}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Approved closure implementation. Default: no execution.")
    parser.add_argument("--config", default="configs/byra_plan_closure.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=["svm_rbf", "random_forest", "xgboost"])
    group.add_argument("--architecture", choices=["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
    parser.add_argument("--feature", choices=["lbp", "hog", "radiomics", "combined"])
    parser.add_argument("--stability-seed", type=int, choices=[20260620, 20260621])
    parser.add_argument("--encoder", help="Auxiliary ResNet-18 encoder from configs/byra_plan_pretraining.yaml")
    parser.add_argument("--experiment-id")
    parser.add_argument("--workspace", type=Path, default=ROOT, help="Data root: registry, cache and results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-cache-mib", type=float)
    args = parser.parse_args(argv)
    if bool(args.model) != bool(args.feature):
        parser.error("A classical model requires --feature, a network does not accept it")
    if args.stability_seed is not None and args.architecture != "resnet18":
        parser.error("The two additional fixed seeds apply only to ResNet-18")
    if args.encoder is not None and args.architecture != "resnet18":
        parser.error("Auxiliary encoders apply only to ResNet-18")
    config_path = ROOT / args.config
    config_path.resolve().relative_to(ROOT.resolve())
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    family = f"closure+{args.feature or 'transfer'}+{args.model or args.architecture}"
    if args.stability_seed is not None:
        config["experiment"]["seed"] = args.stability_seed
        family = f"closure_stability+resnet18+{args.stability_seed}"
    encoder = None
    if args.encoder is not None:
        encoder = load_encoder(args.encoder)
        family = f"closure_pretraining+resnet18+{args.encoder}"
        if args.stability_seed is not None:
            family += f"+{args.stability_seed}"
    if not args.execute:
        print(json.dumps({"mode": "dry_run", "training_started": False,
                          "config": args.config, "feature": args.feature,
                          "model": args.model or args.architecture,
                          "protocol": config["protocol_version"],
                          "prerequisites": ["committed code", "approved resource budget", "verified cache"]}))
        return
    if not all(value is not None and np.isfinite(value) and value > 0
               for value in [args.max_seconds, args.max_cache_mib]):
        parser.error("Execution needs positive finite --max-seconds and --max-cache-mib")
    require_committed_code(ROOT)
    data = args.workspace.resolve()
    encoder_path = None
    if encoder is not None:
        encoder_path = (data / encoder["checkpoint"]).resolve()
        encoder_path.relative_to((data / "experiments/cache").resolve())
        if file_sha256(encoder_path) != encoder["sha256"]:
            raise ValueError("Auxiliary encoder checkpoint hash mismatch")
    if args.stability_seed is not None or encoder is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("ResNet-18 stability and pretraining runs must use CUDA")
        existing = pd.read_csv(data / "experiments/registry.csv")
        if (existing.family.eq(family) & existing.status.eq("completed")).any():
            raise RuntimeError("This configuration is already registered")
    experiment_id = args.experiment_id or next_experiment_id(
        data / "experiments/registry.csv", today=datetime.now(LIMA).date())
    if not re.fullmatch(r"EXP-\d{8}-\d{3}", experiment_id):
        raise ValueError("Invalid experiment ID")
    if experiment_id in set(pd.read_csv(data / "experiments/registry.csv").experiment_id):
        raise ValueError("Experiment ID already registered")
    output = (data / config["experiment"]["output_root"] / experiment_id).resolve()
    output.relative_to((data / "experiments/results").resolve())
    work = data / "experiments/work" / experiment_id
    checkpoint_dir = data / "experiments/cache/plan_closure" / experiment_id
    for path in [output, work, checkpoint_dir]:
        if path.exists():
            raise FileExistsError(path)
    work.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    started = time.perf_counter()
    config["run"] = {"feature": args.feature, "model": args.model, "architecture": args.architecture,
                     "max_seconds": args.max_seconds, "max_cache_mib": args.max_cache_mib}
    if encoder is not None:
        config["run"]["initialization"] = {"encoder": args.encoder, **encoder}
    (work / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    environment = environment_snapshot(ROOT)
    environment.update(created_at=datetime.now(LIMA).isoformat(), psutil=psutil.__version__,
                       cpu_logical_count=psutil.cpu_count(), available_ram_bytes=psutil.virtual_memory().available,
                       torch_num_threads=torch.get_num_threads(),
                       torch_num_interop_threads=torch.get_num_interop_threads())
    write_json(work / "environment.json", environment)
    source_paths = sorted({*ROOT.glob("src/nafld_benchmark/*.py"),
                           ROOT / "scripts/run_plan_closure.py", config_path,
                           *([ROOT / PRETRAINING_CONFIG] if encoder else []),
                           ROOT / "requirements-lock.txt", ROOT / "requirements-benchmark.txt"})
    source_hashes = {
        path.relative_to(ROOT).as_posix(): file_sha256(path) for path in source_paths
    }
    write_json(work / "source_hashes.json", source_hashes)
    checkpoint_rows, profile_rows = [], []

    def step(fields):
        write_json(work / "progress.json", {"state": "running", **fields})
        elapsed = time.perf_counter() - started
        size = sum(p.stat().st_size for p in checkpoint_dir.rglob("*") if p.is_file())
        if elapsed > args.max_seconds or size > args.max_cache_mib * 1024**2:
            raise RuntimeError("Approved session budget exceeded at a fit boundary")

    def completed_fold(outer, tables):
        write_tables(tables, work)
        write_json(work / "progress.json", {"state": "partial", "last_completed_outer_fold": outer})

    def save_final(outer, model, calibrators, test_values):
        checkpoint = checkpoint_dir / f"fold_{outer}.{'joblib' if args.model else 'pt'}"
        before = time.perf_counter()
        if args.model:
            joblib.dump(model, checkpoint, compress=3)
        else:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
        calibration_path = checkpoint_dir / f"fold_{outer}_calibrators.joblib"
        joblib.dump(calibrators, calibration_path, compress=3)
        checkpoint_rows.append({"outer_fold": outer,
            "checkpoint": checkpoint.relative_to(data).as_posix(), "checkpoint_sha256": file_sha256(checkpoint),
            "model_bytes": checkpoint.stat().st_size,
            "calibrators_path": calibration_path.relative_to(data).as_posix(),
            "calibrators_sha256": file_sha256(calibration_path),
            "calibrators_bytes": calibration_path.stat().st_size, "serialization_seconds": time.perf_counter() - before})
        if not args.model:
            checkpoint_rows[-1].update(
                parameter_count=sum(p.numel() for p in model.parameters()),
                parameter_fp32_bytes=sum(p.numel() * 4 for p in model.parameters()))
        pd.DataFrame(checkpoint_rows).to_csv(work / "checkpoints.csv", index=False)
        for batch_size in config["cost"]["batch_sizes"]:
            values = test_values[:batch_size]
            if args.model:
                function = lambda: _raw_scores(model, values)
                cuda, scope = False, "features_to_raw_score"
            else:
                dummy = pd.DataFrame({"sample_id": [f"timing-{i}" for i in range(len(values))],
                                      "patient_id": ["timing"] * len(values), "label": [0] * len(values)})
                dataset = UltrasoundDataset(values, dummy, np.arange(len(values)), False)
                tensor = torch.stack([dataset[i][0] for i in range(len(values))]).to(next(model.parameters()).device)
                model.eval()
                cuda = tensor.device.type == "cuda"
                scope = "normalized_tensor_to_logit"

                def function():
                    with torch.inference_mode():
                        return model(tensor)
            values_profile = _profile(function, cuda, config["cost"]["warmup"], config["cost"]["repeats"])
            values_profile["images_per_second_at_median"] = len(values) * 1000 / values_profile["latency_batch_ms_median"]
            profile_rows.append({"outer_fold": outer, "batch_size": len(values), "scope": scope,
                                 "device": "cuda" if cuda else "cpu", **values_profile})
        pd.DataFrame(checkpoint_rows).to_csv(work / "checkpoints.csv", index=False)
        pd.DataFrame(profile_rows).to_csv(work / "inference_cost.csv", index=False)

    try:
        images, features, names, metadata, splits = read_cached_inputs(config, args.feature, data / "experiments/cache/byra_sector_v1")
        metadata.to_csv(work / "data_manifest.csv", index=False, lineterminator="\n")
        splits.to_csv(work / "splits.csv", index=False, lineterminator="\n")
        pd.DataFrame({"index": np.arange(len(names)), "name": names}).to_csv(work / "feature_names.csv", index=False)
        kwargs = dict(seed=config["experiment"]["seed"], inner_folds=config["split"]["inner_folds"],
                      isotonic=True, on_final=save_final, on_step=step, on_fold=completed_fold)
        if args.model:
            result = run_classical_closure(features, metadata, splits, args.model, **kwargs)
        else:
            deep = config["deep_models"]
            result = run_deep_closure(images, metadata, splits, args.architecture,
                candidates=deep["candidates"], batch_size=deep["batch_size"],
                head_epochs=deep["max_epochs_head"], finetune_epochs=deep["max_epochs_finetune"],
                patience=deep["early_stopping_patience"], encoder_checkpoint=encoder_path, **kwargs)
        tables = result.tables()
        write_tables(tables, work)
        predictions = tables["predictions_patient"]
        metrics = stratified_patient_bootstrap(predictions, config["uncertainty"]["bootstrap_replicates"],
                                               config["experiment"]["seed"])
        write_json(work / "metrics.json", metrics)
        save_evaluation_figures(predictions, work / "figures")
        environment["runtime_seconds"] = time.perf_counter() - started
        write_json(work / "environment.json", environment)
        require_committed_code(ROOT)
        commit, _ = git_revision(ROOT)
        if commit != environment["git_commit"] or any(
            file_sha256(ROOT / name) != digest for name, digest in source_hashes.items()
        ):
            raise RuntimeError("Code or configuration changed during the experiment")
        initialization = (f"\n- Inicializacion: {args.encoder} (SHA-256 `{encoder['sha256'][:12]}`)."
                          if encoder else "")
        summary = f"""# {experiment_id}: cierre {args.feature or ''} {args.model or args.architecture}{' ' + args.encoder if encoder else ''}

- Protocolo: plan_closure_v1.
- Predicciones externas: {len(predictions)} pacientes y {len(tables['predictions_image'])} imagenes.
- AUROC paciente: {metrics['auroc']['value']:.3f}.
- Politica primaria: calibracion sigmoide por imagen y promedio por paciente.
- Isotonica: sensibilidad exploratoria, con estados degenerados registrados.
- Commit: `{commit}`.{initialization}
- Limite: validacion interna, no nueva cohorte ni evidencia clinica externa.
"""
        (work / "summary.md").write_text(summary, encoding="utf-8")
        write_json(work / "artifact_hashes.json", {
            p.relative_to(work).as_posix(): file_sha256(p) for p in work.rglob("*")
            if p.is_file() and p.name not in {"progress.json", "run_state.json", "artifact_hashes.json"}
        })
        step({"stage": "finalize"})
        write_json(work / "run_state.json", {"state": "artifacts_complete", "experiment_id": experiment_id})
        output.parent.mkdir(parents=True, exist_ok=True)
        work.resolve().relative_to((data / "experiments/work").resolve())
        work.rename(output)
        append_registry(data / "experiments/registry.csv", {
            "experiment_id": experiment_id, "date": datetime.now(LIMA).date().isoformat(),
            "status": "completed", "family": family,
            "dataset": "byra_2018", "config": (output / "config.yaml").relative_to(data).as_posix(),
            "git_commit": commit[:12], "split_hash": split_hash(splits), "primary_metric": "patient_auroc",
            "primary_value": metrics["auroc"]["value"], "artifact_dir": output.relative_to(data).as_posix(),
            "notes": "plan_closure_v1, sigmoid image mean, new series"
                     + (f", encoder {args.encoder} sha256 {encoder['sha256'][:12]}" if encoder else ""),
        })
        append_markdown_log(data / "experiments/EXPERIMENT_LOG.md", summary)
        write_json(output / "run_state.json", {"state": "completed", "experiment_id": experiment_id})
        print(json.dumps({"experiment_id": experiment_id, "artifact_dir": str(output)}))
    except (Exception, KeyboardInterrupt) as error:
        if work.exists():
            write_json(work / "run_state.json", {"state": "incomplete", "error_type": type(error).__name__})
        elif output.exists():
            write_json(output / "run_state.json", {"state": "registration_incomplete",
                                                   "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
