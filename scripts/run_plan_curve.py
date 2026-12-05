from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from nafld_benchmark.closure import run_classical_closure, run_deep_closure
from nafld_benchmark.curve_design import make_learning_subsets
from nafld_benchmark.evaluation import binary_metrics
from nafld_benchmark.paired import align_predictions, draw_weights, metric_intervals, stratified_draws, weighted_metrics
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import append_markdown_log, append_registry, environment_snapshot, file_sha256, git_revision, next_experiment_id, write_json
from run_plan_closure import ROOT, read_cached_inputs, require_committed_code, validate_config


def set_outputs(work, scope, key, tables, source):
    target = work / scope
    target.mkdir(exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(target / f"{name}.csv", index=False)
    files = {p.name: file_sha256(p) for p in target.iterdir()}
    write_json(target / "_complete.json", {"key": key, "source": source, "hashes": files})


def resume_outputs(work, scope, key):
    target = work / scope
    if not target.exists():
        return None
    mark = json.loads((target / "_complete.json").read_text(encoding="utf-8"))
    if mark["key"] != key or any(file_sha256(target / p) != v for p, v in mark["hashes"].items()):
        raise ValueError(f"Unverified curve scenario: {scope}")
    return pd.read_csv(target / "predictions_patient.csv")


def main():
    parser = argparse.ArgumentParser(description="One reproducible learning curve, all 25 scenarios")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--architecture", choices=["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
    selection.add_argument("--model", choices=["svm_rbf", "random_forest", "xgboost"])
    parser.add_argument("--feature", choices=["lbp", "hog", "radiomics", "combined"])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--experiment-id")
    args = parser.parse_args()
    if bool(args.model) != bool(args.feature):
        parser.error("A classical model requires a feature family")
    if not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("Positive and finite session budget required")
    if not args.execute:
        print("Dry run. No training or artifact writes.")
        return
    require_committed_code(ROOT)
    if args.architecture and not torch.cuda.is_available():
        raise RuntimeError("Cannot run deep learning curve without CUDA")
    workspace = args.workspace.resolve()
    registry = workspace / "experiments/registry.csv"
    now = datetime.now(timezone(timedelta(hours=-5)))
    ledger = pd.read_csv(registry)
    eid = args.experiment_id or next_experiment_id(registry, today=now.date())
    if not re.fullmatch(r"EXP-\d{8}-\d{3}", eid) or eid in set(ledger.experiment_id):
        raise ValueError("Invalid or already registered experiment ID")
    out = workspace / "experiments/results" / eid
    work = workspace / "experiments/work" / eid
    if out.exists():
        raise FileExistsError(out)
    config_path = ROOT / "configs/byra_plan_closure.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    images, features, _, metadata, splits = read_cached_inputs(
        config, args.feature, workspace / "experiments/cache/byra_sector_v1")
    seed = config["experiment"]["seed"]
    fractions, repeats = config["learning_curve"]["fractions"], config["learning_curve"]["repeats"]
    if fractions != [.2, .4, .6, .8, 1.] or repeats != 5:
        raise ValueError("Expected five fixed fractions x five repetitions")
    design = make_learning_subsets(splits, fractions, repeats, seed)
    commit, _ = git_revision(ROOT)
    model = f"{args.feature}+{args.model}" if args.model else f"transfer+{args.architecture}"
    settings = {"protocol": "learning_curve_plan_closure_v1", "model": model, "commit": commit,
                "config_sha256": file_sha256(config_path), "split_sha256": split_hash(splits),
                "fractions": fractions, "repetitions": repeats, "seed": seed,
                "retain_weights": False, "seed_increment_per_repetition": 100_000}
    if work.exists():
        if not args.experiment_id or settings != json.loads((work / "config.json").read_text(encoding="utf-8")):
            raise ValueError("Explicit experiment ID and unchanged configuration required to resume")
        pd.testing.assert_frame_equal(design, pd.read_csv(work / "learning_subsets.csv"))
    else:
        work.mkdir(parents=True)
        write_json(work / "config.json", settings)
        design.to_csv(work / "learning_subsets.csv", index=False)
        splits.to_csv(work / "splits.csv", index=False)
    environment = environment_snapshot(ROOT)
    attempt = len(list(work.glob("environment_attempt_*.json"))) + 1
    write_json(work / f"environment_attempt_{attempt}.json", {**environment, "max_seconds": args.max_seconds})
    start = time.perf_counter()

    def step(fields):
        if shutil.disk_usage(work).free < 4 * 1024**3:
            raise RuntimeError("Less than 4 GiB available")
        if time.perf_counter() - start > args.max_seconds:
            raise RuntimeError("Approved session budget exceeded at a fit boundary")

    rows, folds = [], []
    try:
        for fraction in fractions:
            for repeat in range(repeats):
                key = {"fraction": fraction, "repetition": repeat}
                group = design[(design.fraction == fraction) & (design.repetition == repeat)]
                selected = group.groupby("outer_fold").patient_id.apply(set).to_dict()
                scope = f"fraction_{round(fraction * 100):03d}_repeat_{repeat}"
                predictions = resume_outputs(work, scope, key)
                if predictions is None:
                    step(key)
                    write_json(work / "progress.json", key)
                    kwargs = dict(seed=seed + 100_000 * repeat, inner_folds=config["split"]["inner_folds"],
                                  isotonic=True, development_patients=selected, on_step=step)
                    if args.model:
                        result = run_classical_closure(features, metadata, splits, args.model, **kwargs)
                    else:
                        deep = config["deep_models"]
                        result = run_deep_closure(images, metadata, splits, args.architecture,
                            candidates=deep["candidates"], batch_size=deep["batch_size"],
                            head_epochs=deep["max_epochs_head"], finetune_epochs=deep["max_epochs_finetune"],
                            patience=deep["early_stopping_patience"], **kwargs)
                    tables = result.tables()
                    keep = ("predictions_patient", "predictions_image", "calibration_diagnostics",
                            "inner_splits", "tuning", "costs", "metrics_by_fold", "training_history",
                            "feature_selection")
                    set_outputs(work, scope, key, {name: tables[name] for name in keep if name in tables}, "refit")
                    predictions = tables["predictions_patient"]
                predictions = align_predictions(splits, predictions)
                pooled = binary_metrics(predictions.label, predictions.probability, predictions.prediction)
                rows.append({**key, "evaluation_patients": len(predictions), **pooled})
                for outer, frame in predictions.groupby("outer_fold"):
                    folds.append({**key, "outer_fold": outer, "development_patients": len(selected[outer]),
                                  **binary_metrics(frame.label, frame.probability, frame.prediction)})
        aggregate = pd.DataFrame(rows)
        aggregate.to_csv(work / "pooled_by_scenario.csv", index=False)
        pd.DataFrame(folds).to_csv(work / "by_fold.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        for _, subset in aggregate.groupby("repetition"):
            ax.plot(subset.fraction, subset.auroc, color="#447992", alpha=.3, marker=".")
        mean = aggregate.groupby("fraction").auroc.mean()
        ax.plot(mean.index, mean.values, color="#154e73", marker="o", label="Media de repeticiones")
        ax.set(xlabel="Fraccion de pacientes de desarrollo", ylabel="AUROC paciente OOF", ylim=(0,1), xticks=fractions)
        ax.legend()
        fig.savefig(work / "learning_curve.png", dpi=170)
        plt.close(fig)
        endpoint_path = work / "fraction_100_repeat_0/predictions_patient.csv"
        endpoint = align_predictions(splits, pd.read_csv(endpoint_path))
        labels = endpoint.label.to_numpy()
        weights = draw_weights(stratified_draws(labels, config["uncertainty"]["bootstrap_replicates"], seed))
        metrics = metric_intervals(weighted_metrics(labels, endpoint.probability.to_numpy(), weights))
        write_json(work / "metrics.json", {"endpoint_100_repeat_0": metrics, "scenarios": len(rows)})
        summary = (f"## {eid} - curva {model}\n\n25 escenarios. Cada replica evalua 55 pacientes OOF, "
                   "sin aumentar el numero de sujetos independientes. Las lineas entre repeticiones son descriptivas.\n")
        (work / "summary.md").write_text(summary, encoding="utf-8")
        write_json(work / "artifact_hashes.json", {p.relative_to(work).as_posix(): file_sha256(p)
            for p in work.rglob("*") if p.is_file() and p.name not in {"run_state.json", "artifact_hashes.json"}})
        require_committed_code(ROOT)
        if git_revision(ROOT)[0] != commit:
            raise RuntimeError("Curve implementation changed during execution")
        work.rename(out)
        append_registry(registry, {"experiment_id": eid, "date": now.date().isoformat(),
            "status": "completed", "family": f"closure_curve+{model}", "dataset": "byra_2018",
            "config": (out / "config.json").relative_to(workspace).as_posix(), "git_commit": commit[:12],
            "split_hash": settings["split_sha256"], "primary_metric": "patient_auroc_100pct_repeat0",
            "primary_value": metrics["auroc"]["value"], "artifact_dir": out.relative_to(workspace).as_posix(),
            "notes": "25 patient-grouped scenarios, 5 repeated subsets per fraction"})
        append_markdown_log(workspace / "experiments/EXPERIMENT_LOG.md", summary)
        write_json(out / "run_state.json", {"state": "completed", "experiment_id": eid})
        print(json.dumps({"experiment_id": eid, "artifact_dir": str(out)}))
    except (Exception, KeyboardInterrupt) as error:
        folder, state = (work, "incomplete") if work.exists() else (out, "registration_incomplete")
        write_json(folder / "run_state.json", {"state": state, "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
