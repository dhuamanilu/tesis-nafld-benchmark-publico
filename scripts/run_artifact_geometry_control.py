from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from nafld_benchmark.artifact_control import artifact_feature_sets
from nafld_benchmark.classical import run_nested_patient_cv
from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import (
    append_markdown_log,
    append_registry,
    environment_snapshot,
    git_revision,
    next_experiment_id,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id")
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    experiment_id = args.experiment_id or next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / "experiments/results" / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)
    config = {
        "experiment": {"seed": 20260630, "bootstrap_replicates": args.bootstrap},
        "models": ["svm_rbf", "random_forest", "xgboost"],
        "feature_sets": ["mask_geometry", "mask_downsample", "mask_combined"],
        "protocol": "docs/ARTIFACT_GEOMETRY_CONTROL_PROTOCOL.md",
    }
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    arrays = np.load(ROOT / "experiments/cache/byra_sector_v1/preprocessed.npz")
    masks = arrays["masks"]
    manifest = pd.read_csv(ROOT / "experiments/cache/byra_sector_v1/manifest.csv")
    splits = pd.read_csv(ROOT / "experiments/cache/byra_sector_v1/splits.csv")
    metadata = manifest[["sample_id", "patient_id", "label", "fat_percent"]]
    feature_sets = artifact_feature_sets(masks)
    prediction_parts = []
    fold_parts = []
    tuning_parts = []
    metric_rows = []
    for feature_name, (features, names) in feature_sets.items():
        pd.DataFrame({"feature_name": names}).to_csv(output / f"features_{feature_name}.csv", index=False, lineterminator="\n")
        for model in config["models"]:
            predictions, folds, tuning = run_nested_patient_cv(
                features, metadata, splits, model, seed=20260630, inner_folds=3
            )
            intervals = stratified_patient_bootstrap(predictions, args.bootstrap, 20260630)
            keys = {"feature_set": feature_name, "model": model}
            prediction_parts.append(predictions.assign(**keys))
            fold_parts.append(folds.assign(**keys))
            tuning_parts.append(tuning.assign(**keys))
            metric_rows.append(
                {
                    **keys,
                    "features": len(names),
                    "auroc": intervals["auroc"]["value"],
                    "auroc_ci_low": intervals["auroc"]["ci_low"],
                    "auroc_ci_high": intervals["auroc"]["ci_high"],
                    "brier": intervals["brier"]["value"],
                    "ece": intervals["ece"]["value"],
                }
            )
    metrics = pd.DataFrame(metric_rows)
    pd.concat(prediction_parts, ignore_index=True).to_csv(output / "predictions_patient.csv", index=False, lineterminator="\n")
    pd.concat(fold_parts, ignore_index=True).to_csv(output / "metrics_by_fold.csv", index=False, lineterminator="\n")
    pd.concat(tuning_parts, ignore_index=True).assign(
        parameters=lambda frame: frame["parameters"].astype(str)
    ).to_csv(output / "tuning.csv", index=False, lineterminator="\n")
    metrics.to_csv(output / "metrics_summary.csv", index=False, lineterminator="\n")
    splits.to_csv(output / "splits.csv", index=False, lineterminator="\n")

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = metrics["feature_set"] + "\n" + metrics["model"]
    errors = np.vstack([metrics["auroc"] - metrics["auroc_ci_low"], metrics["auroc_ci_high"] - metrics["auroc"]])
    ax.bar(np.arange(len(metrics)), metrics["auroc"], yerr=errors, capsize=3, color="#33658A")
    ax.axhline(0.5, color="0.5", linestyle="--")
    ax.set_xticks(np.arange(len(metrics)), labels, rotation=35, ha="right")
    ax.set_ylim(0.25, 1.0)
    ax.set_ylabel("AUROC paciente (IC95%)")
    ax.set_title("Control negativo: prediccion usando solo la mascara")
    fig.tight_layout()
    fig.savefig(figures / "mask_only_auroc.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    primary = metrics.loc[(metrics["feature_set"] == "mask_combined") & (metrics["model"] == "svm_rbf")].iloc[0]
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    write_json(output / "metrics.json", {"primary": primary.to_dict(), "interpretation": "negative_control_only"})
    conclusion = "compatible con azar" if primary["auroc_ci_low"] <= 0.5 <= primary["auroc_ci_high"] else "incompatible con azar"
    summary = f"""# {experiment_id}: control negativo de geometria

- Mascara combinada + SVM: AUROC {primary['auroc']:.3f} (IC95% {primary['auroc_ci_low']:.3f}-{primary['auroc_ci_high']:.3f}).
- Interpretacion preespecificada: {conclusion}.
- Duracion: {environment['runtime_seconds']:.1f} segundos.

El control usa solo forma y padding del sector. No mide anatomia, no localiza
el higado y no convierte una auditoria de artefactos en validacion clinica.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    commit, _ = git_revision()
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "artifact_geometry_control",
            "dataset": "byra_2018_masks_only",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_hash(splits),
            "primary_metric": "mask_only_patient_auroc",
            "primary_value": primary["auroc"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Negative control using sector geometry only; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - control negativo de geometria

- Estado: `completed`; mascara combinada + SVM AUROC {primary['auroc']:.3f} (IC95% {primary['auroc_ci_low']:.3f}-{primary['auroc_ci_high']:.3f}).
- Interpretacion: {conclusion}.
- Artefactos: `{str(output.relative_to(ROOT)).replace(chr(92), '/')}/`.
""",
    )


if __name__ == "__main__":
    main()
