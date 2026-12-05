from __future__ import annotations

import ast
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
import joblib
from sklearn.metrics import roc_auc_score

from nafld_benchmark.classical import _fit, _raw_scores, make_estimator
from nafld_benchmark.evaluation import aggregate_patient_predictions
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
CACHE = ROOT / "experiments" / "cache" / "byra_sector_v1"
SOURCE_EXPERIMENT = ROOT / "experiments" / "results" / "EXP-20260619-001"


def stratified_subsample(
    patients: pd.DataFrame, fraction: float, rng: np.random.Generator
) -> set[str]:
    selected = []
    for _, group in patients.groupby("label"):
        count = len(group) if fraction == 1.0 else max(2, round(len(group) * fraction))
        count = min(count, len(group))
        selected.extend(rng.choice(group["patient_id"], size=count, replace=False))
    return set(selected)


def main() -> None:
    started = time.perf_counter()
    config = yaml.safe_load(
        (ROOT / "configs" / "byra_benchmark.yaml").read_text(encoding="utf-8")
    )
    experiment_id = next_experiment_id(ROOT / "experiments" / "registry.csv")
    output = ROOT / "experiments" / "results" / experiment_id
    figures = output / "figures"
    figures.mkdir(parents=True)

    cached = joblib.load(CACHE / "features_lbp.joblib")
    features = cached["values"]
    manifest = pd.read_csv(CACHE / "manifest.csv")
    metadata = manifest[["sample_id", "patient_id", "label", "fat_percent"]]
    splits = pd.read_csv(CACHE / "splits.csv")
    fold_map = splits.set_index("patient_id")["outer_fold"]
    assignments = metadata["patient_id"].map(fold_map).to_numpy()
    tuning = pd.read_csv(SOURCE_EXPERIMENT / "tuning.csv")
    tuning["selected"] = tuning["selected"].astype(str).str.lower() == "true"
    parameters = {
        int(row.outer_fold): ast.literal_eval(row.parameters)
        for row in tuning[tuning["selected"]].itertuples()
    }

    rows = []
    for fraction in config["learning_curve"]["fractions"]:
        for repeat in range(config["learning_curve"]["repeats"]):
            rng = np.random.default_rng(config["experiment"]["seed"] + repeat)
            for outer_fold in sorted(splits["outer_fold"].unique()):
                train_patients = splits[splits["outer_fold"] != outer_fold][
                    ["patient_id", "label"]
                ]
                selected = stratified_subsample(train_patients, fraction, rng)
                train_mask = metadata["patient_id"].isin(selected).to_numpy()
                test_mask = assignments == outer_fold
                estimator = make_estimator(
                    "svm_rbf", parameters[outer_fold], config["experiment"]["seed"] + repeat
                )
                _fit(estimator, features[train_mask], metadata.loc[train_mask])
                image_predictions = metadata.loc[
                    test_mask, ["sample_id", "patient_id", "label"]
                ].copy()
                image_predictions["probability"] = _raw_scores(
                    estimator, features[test_mask]
                )
                patient = aggregate_patient_predictions(image_predictions)
                rows.append(
                    {
                        "fraction": fraction,
                        "repeat": repeat,
                        "outer_fold": outer_fold,
                        "training_patients": len(selected),
                        "patient_auroc": roc_auc_score(
                            patient["label"], patient["probability"]
                        ),
                    }
                )
    details = pd.DataFrame(rows)
    summary = (
        details.groupby("fraction", as_index=False)
        .agg(
            training_patients=("training_patients", "mean"),
            mean_auroc=("patient_auroc", "mean"),
            std_auroc=("patient_auroc", "std"),
            min_auroc=("patient_auroc", "min"),
            max_auroc=("patient_auroc", "max"),
            evaluations=("patient_auroc", "size"),
        )
    )
    details.to_csv(output / "learning_curve_details.csv", index=False, lineterminator="\n")
    summary.to_csv(output / "learning_curve_summary.csv", index=False, lineterminator="\n")
    splits.to_csv(output / "splits.csv", index=False, lineterminator="\n")
    effective = {
        "source_experiment": "EXP-20260619-001",
        "model": "lbp+svm_rbf",
        "fractions": config["learning_curve"]["fractions"],
        "repeats": config["learning_curve"]["repeats"],
        "seed": config["experiment"]["seed"],
    }
    (output / "config.yaml").write_text(
        yaml.safe_dump(effective, sort_keys=False), encoding="utf-8"
    )

    x = summary["training_patients"].to_numpy()
    mean = summary["mean_auroc"].to_numpy()
    std = summary["std_auroc"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(x, mean, marker="o", linewidth=2, color="#1f77b4")
    ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), alpha=0.2)
    ax.axhline(0.5, color="0.5", linestyle="--")
    ax.set(
        xlabel="Pacientes de entrenamiento por fold",
        ylabel="AUROC paciente (media de folds y repeticiones)",
        title="Curva de aprendizaje LBP + SVM",
        ylim=(0.35, 1.0),
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "learning_curve_lbp_svm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    final = summary.iloc[-1]
    trend = float(summary.iloc[-1].mean_auroc - summary.iloc[0].mean_auroc)
    commit, _ = git_revision()
    text = f"""# {experiment_id}: curva de aprendizaje LBP + SVM

- Entrenamiento: {summary.iloc[0].training_patients:.0f} a {final.training_patients:.0f} pacientes por fold.
- AUROC media inicial: {summary.iloc[0].mean_auroc:.3f}.
- AUROC media al 100%: {final.mean_auroc:.3f}.
- Cambio observado: {trend:+.3f}.
- Cada punto resume {int(final.evaluations)} evaluaciones fold-repeticion.
- Commit: `{commit}`.

La banda representa una desviacion estandar descriptiva, no un intervalo de
confianza independiente: folds y repeticiones comparten pacientes de test.
"""
    (output / "summary.md").write_text(text, encoding="utf-8")
    append_registry(
        ROOT / "experiments" / "registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "learning_curve_lbp_svm",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_hash(splits),
            "primary_metric": "mean_fold_auroc_100pct",
            "primary_value": final.mean_auroc,
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Patient learning curve; 5 repeats; trend {trend:+.3f}",
        },
    )
    append_markdown_log(
        ROOT / "experiments" / "EXPERIMENT_LOG.md",
        f"""## {experiment_id} - curva de aprendizaje LBP + SVM

- Estado: `completed`
- Pacientes de entrenamiento por fold: {summary.iloc[0].training_patients:.0f}-{final.training_patients:.0f}
- AUROC media: {summary.iloc[0].mean_auroc:.3f} -> {final.mean_auroc:.3f} ({trend:+.3f})
- Artefactos: `experiments/results/{experiment_id}/`
""",
    )
    print(f"experiment_id={experiment_id}")
    print(f"learning_curve_trend={trend:.6f}")


if __name__ == "__main__":
    main()
