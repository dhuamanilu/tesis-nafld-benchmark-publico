from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from nafld_benchmark.calibration import IMAGE_MEAN
from nafld_benchmark.deep import create_model
from nafld_benchmark.explainability import GradCam, artifact_variants, attention_metrics, image_tensor, map_agreement, occlusion_map, predict_probabilities
from nafld_benchmark.paired import align_predictions
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import append_markdown_log, append_registry, environment_snapshot, file_sha256, git_revision, next_experiment_id, write_json
if __package__:
    from .run_explainability_audit import PlattWrappedModel, bootstrap_mean, error_label, save_contact_sheet, select_error_examples
    from .run_plan_closure import ROOT, read_cached_inputs, require_committed_code
else:
    from run_explainability_audit import PlattWrappedModel, bootstrap_mean, error_label, save_contact_sheet, select_error_examples
    from run_plan_closure import ROOT, read_cached_inputs, require_committed_code


def verified_file(root, name, expected_hash):
    path = (root / name).resolve()
    path.relative_to(root.resolve())
    if file_sha256(path) != expected_hash:
        raise ValueError(f"Fingerprint mismatch: {path.name}")
    return path


def representative_indices(rows):
    distances = abs(rows.probability - rows.groupby("patient_id").probability.transform("mean"))
    return distances.groupby(rows.patient_id).idxmin().to_dict()


ARCHITECTURES = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0",
                 "mobilenet_v3_small": "MobileNetV3-Small"}


def gradcam_target(base, architecture):
    """Last convolutional stage: layer4 for ResNet-18, last features block otherwise."""
    return (base.layer4, "layer4") if architecture == "resnet18" else (base.features[-1], "features[-1]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--architecture", choices=sorted(ARCHITECTURES), default="resnet18")
    args = parser.parse_args()
    if not args.execute:
        print("Dry run. No cache reads or attribution.")
        return
    require_committed_code(ROOT)
    workspace = args.workspace.resolve()
    ledger_path = workspace / "experiments/registry.csv"
    ledger = pd.read_csv(ledger_path)
    arch = args.architecture
    label = ARCHITECTURES[arch]
    entries = ledger.loc[ledger.family.eq(f"closure+transfer+{arch}") & ledger.status.eq("completed")]
    if len(entries) != 1:
        raise ValueError(f"Exactly one primary, completed {label} source is required")
    source = entries.iloc[0]
    folder = (workspace / source.artifact_dir).resolve()
    folder.relative_to(workspace / "experiments/results")
    state = json.loads((folder / "run_state.json").read_text(encoding="utf-8"))
    if state["state"] != "completed":
        raise ValueError("Source artifacts not complete")
    hashes = json.loads((folder / "artifact_hashes.json").read_text(encoding="utf-8"))
    files = ["predictions_image.csv", "predictions_patient.csv", "config.yaml", "checkpoints.csv"]
    for name in files:
        verified_file(folder, name, hashes[name])
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    if config["protocol_version"] != "plan_closure_v1" or config["run"]["architecture"] != arch:
        raise ValueError("Incorrect source protocol")
    cache = workspace / "experiments/cache/byra_sector_v1"
    images, _, _, metadata, splits = read_cached_inputs(config, None, cache)
    with np.load(cache / "preprocessed.npz", allow_pickle=False) as archive:
        masks = archive["masks"]
    if split_hash(splits) != source.split_hash:
        raise ValueError("Incorrect source split")
    patients = align_predictions(splits, pd.read_csv(folder / "predictions_patient.csv"))
    examples = select_error_examples(patients.assign(error_type=error_label(patients), frozen_id=f"{label} OOF"))
    predictions = pd.read_csv(folder / "predictions_image.csv")
    if len(predictions) != len(metadata) or not predictions.sample_id.is_unique or set(predictions.aggregation) != {IMAGE_MEAN}:
        raise ValueError("Incomplete or incompatible source predictions")
    rows = metadata[["sample_id", "patient_id", "label"]].merge(
        predictions[["sample_id", "patient_id", "label", "outer_fold", "probability"]],
        on=["sample_id", "patient_id", "label"], how="left", validate="one_to_one")
    folds = rows.patient_id.map(splits.set_index("patient_id").outer_fold)
    if not rows.outer_fold.equals(folds) or not rows.probability.between(0, 1).all():
        raise ValueError("Incorrect OOF source image alignment")
    chosen = set(representative_indices(rows).values())
    checkpoints = pd.read_csv(folder / "checkpoints.csv").set_index("outer_fold", verify_integrity=True)
    if set(checkpoints.index) != set(splits.outer_fold):
        raise ValueError("Missing fold checkpoint")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    now = datetime.now(timezone(timedelta(hours=-5)))
    eid = next_experiment_id(ledger_path, now.date())
    work = workspace / "experiments/work" / eid
    out = workspace / "experiments/results" / eid
    if out.exists():
        raise FileExistsError(out)
    work.mkdir(parents=True, exist_ok=False)
    try:
        env = environment_snapshot(ROOT)
        write_json(work / "environment.json", {**env, "device_used": str(device)})
        write_json(work / "config.json", {"source": source.experiment_id, "source_commit": source.git_commit,
                   "split_hash": source.split_hash, "source_artifact_hashes": {name: hashes[name] for name in files},
                   "architecture": arch, "gradcam_layer": gradcam_target(create_model(arch, imagenet=False), arch)[1], "occlusion_grid": 7, "artifact_band_fraction": .12,
                   "representative": "closest to calibrated mean per patient"})
        checkpoints.to_csv(work / "source_checkpoint_hashes.csv")
        splits.to_csv(work / "splits.csv", index=False)
        attention, perturbation, agreements, example_maps = [], [], [], {}
        for fold, info in checkpoints.iterrows():
            write_json(work / "progress.json", {"fold": int(fold)})
            cache_root = workspace / "experiments/cache/plan_closure"
            model_path = verified_file(workspace, info.checkpoint, info.checkpoint_sha256)
            calibration_path = verified_file(workspace, info.calibrators_path, info.calibrators_sha256)
            for path in [model_path, calibration_path]:
                path.relative_to(cache_root.resolve())
            base = create_model(arch, imagenet=False)
            base.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
            cal = joblib.load(calibration_path)[f"sigmoid:{IMAGE_MEAN}"].model
            model = PlattWrappedModel(base, float(cal.coef_[0, 0]), float(cal.intercept_[0])).to(device).eval()
            test = np.flatnonzero(folds.to_numpy() == fold)
            baseline = predict_probabilities(model, images[test], device, 32)
            if not np.allclose(baseline, rows.iloc[test].probability, atol=2e-5, rtol=0):
                raise ValueError(f"Reconstructed probabilities do not match original fold {fold}")
            gradcam = GradCam(model, gradcam_target(base, arch)[0])
            try:
                for idx in test:
                    row = rows.iloc[idx]
                    key = row[["sample_id", "patient_id", "outer_fold"]].to_dict()
                    heatmap = gradcam(image_tensor(images[idx], device)).heatmap
                    attention.append({**key, **attention_metrics(heatmap, masks[idx])})
                    if idx in chosen:
                        occlusion, _ = occlusion_map(model, images[idx], masks[idx], device, grid=7)
                        agreements.append({**key, "agreement": map_agreement(heatmap, occlusion, masks[idx])})
                        if row.patient_id in set(examples.patient_id):
                            example_maps[(f"{label} OOF", row.patient_id)] = (images[idx], heatmap, occlusion)
            finally:
                gradcam.close()
            for kind in ["outside_white", "top_band_white", "right_band_white", "corner_marker", "central_occlusion"]:
                variants = np.stack([artifact_variants(images[idx], masks[idx], .12)[kind] for idx in test])
                delta = predict_probabilities(model, variants, device, 32) - baseline
                perturbation.append(rows.iloc[test][["sample_id", "patient_id", "outer_fold"]].assign(
                    perturbation=kind, absolute_probability_delta=np.abs(delta)))
            del gradcam, model, base
            torch.cuda.empty_cache()
            pd.DataFrame(attention).to_csv(work / "attention.csv", index=False)
            pd.DataFrame(agreements).to_csv(work / "occlusion_agreement.csv", index=False)
            pd.concat(perturbation).to_csv(work / "perturbations.csv", index=False)
        by_patient = pd.DataFrame(attention).groupby("patient_id").sector_attention_fraction.mean()
        deltas = pd.concat(perturbation).groupby(["perturbation", "patient_id"]).absolute_probability_delta.mean()
        def interval(values, seed):
            values = np.asarray(values, dtype=float)
            finite = np.isfinite(values)
            return {"patients_evaluable": int(finite.sum()), **(bootstrap_mean(values[finite], seed, 2000) if finite.any() else {})}
        seed = 20260630
        metrics = {"attention_sector": interval(by_patient, seed),
                   "occlusion_agreement": interval(pd.DataFrame(agreements).agreement, seed + 1),
                   "perturbations": {name: interval(group, seed + 2) for name, group in deltas.groupby(level=0)},
                   "images": len(attention), "patients": len(patients)}
        chart = pd.DataFrame(metrics["perturbations"]).T
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        y = np.arange(len(chart))
        ax.hlines(y, chart.ci_low, chart.ci_high)
        ax.scatter(chart["mean"], y, color="#16435c")
        ax.set(yticks=y, yticklabels=chart.index, xlabel="Cambio absoluto de probabilidad, media por paciente",
               title=f"{label}: perturbaciones en imagenes fuera de entrenamiento")
        fig.savefig(work / "oof_perturbations.png", dpi=160)
        plt.close(fig)
        save_contact_sheet(examples, example_maps, work / "oof_examples_local_only.png")
        write_json(work / "metrics.json", metrics)
        summary = (f"## {eid} - explicabilidad OOF de {label}\n\nFuente: {source.experiment_id}. "
                   "Checkpoints especificos del fold, predicciones reproducidas antes de calcular "
                   "atribuciones. Las mascaras representan el sector ecografico, no el higado.\n")
        (work / "summary.md").write_text(summary, encoding="utf-8")
        write_json(work / "artifact_hashes.json", {p.name: file_sha256(p) for p in work.iterdir() if p.is_file()})
        commit, _ = git_revision(ROOT)
        if commit != env["git_commit"]:
            raise RuntimeError("Code changed during attribution")
        work.rename(out)
        append_registry(ledger_path, {"experiment_id": eid, "date": now.date().isoformat(), "status": "completed",
            "family": f"closure_attribution+{arch}", "dataset": "byra_2018",
            "config": (out / "config.json").relative_to(workspace).as_posix(), "git_commit": commit[:12],
            "split_hash": source.split_hash, "primary_metric": "evaluable_oof_images", "primary_value": len(attention),
            "artifact_dir": out.relative_to(workspace).as_posix(), "notes": f"Fold-specific {label} attribution and perturbations"})
        append_markdown_log(workspace / "experiments/EXPERIMENT_LOG.md", summary)
        write_json(out / "run_state.json", {"state": "completed", "experiment_id": eid})
        print(json.dumps({"experiment_id": eid, "artifact_dir": str(out)}))
    except (Exception, KeyboardInterrupt) as error:
        folder, state = (work, "incomplete") if work.exists() else (out, "registration_incomplete")
        write_json(folder / "run_state.json", {"state": state, "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
