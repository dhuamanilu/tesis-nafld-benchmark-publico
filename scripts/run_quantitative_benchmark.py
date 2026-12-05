from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.plots import save_evaluation_figures
from nafld_benchmark.quantitative import (
    QuantitativeDataset,
    aggregate_repeated_predictions,
    load_nhanes,
    load_pswe_qus,
    load_rad23,
    repeated_nested_predictions,
    source_manifest,
    summarize_repeats,
)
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
    parser.add_argument("--config", default="configs/quantitative_benchmark.yaml")
    parser.add_argument("--dataset", choices=["pswe_qus", "rad23", "nhanes"], required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--bootstrap", type=int)
    return parser.parse_args()


def load_dataset(name: str, config: dict) -> QuantitativeDataset:
    data = config["data"]
    if name == "pswe_qus":
        return load_pswe_qus(ROOT / data[name]["path"])
    if name == "rad23":
        return load_rad23(ROOT / data[name]["path"])
    return load_nhanes(ROOT / data[name]["directory"], data[name]["minimum_age"])


def primary_specification(name: str) -> tuple[str, str, str]:
    return {
        "pswe_qus": ("steatosis_ge_1", "all_quantitative", "random_forest"),
        "rad23": ("pdff_ge_5", "all_three", "logistic_l2"),
        "nhanes": ("cap_ge_274", "clinical_core", "logistic_l2"),
    }[name]


def published_aurocs(name: str) -> dict[tuple[str, str], float]:
    if name == "pswe_qus":
        return {
            ("steatosis_ge_1", "pswe_only"): 0.60,
            ("steatosis_ge_1", "all_quantitative"): 0.90,
            ("steatosis_ge_2", "pswe_only"): 0.63,
            ("steatosis_ge_2", "all_quantitative"): 0.81,
            ("steatosis_ge_3", "pswe_only"): 0.62,
            ("steatosis_ge_3", "all_quantitative"): 0.78,
        }
    if name == "rad23":
        return {
            ("pdff_ge_5", "ugap"): 0.92,
            ("pdff_ge_5", "ugap_ibsc"): 0.93,
            ("pdff_ge_5", "ugap_snr"): 0.95,
            ("pdff_ge_5", "all_three"): 0.96,
        }
    return {}


def save_progress(
    output: Path,
    predictions: list[pd.DataFrame],
    repeat_metrics: list[pd.DataFrame],
    fold_metrics: list[pd.DataFrame],
    splits: list[pd.DataFrame],
    summary_rows: list[dict],
) -> None:
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions_repeated.csv.gz",
        index=False,
        lineterminator="\n",
        float_format="%.10g",
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    pd.concat(repeat_metrics, ignore_index=True).to_csv(
        output / "metrics_by_repeat.csv", index=False, lineterminator="\n"
    )
    pd.concat(fold_metrics, ignore_index=True).to_csv(
        output / "metrics_by_fold.csv", index=False, lineterminator="\n"
    )
    pd.concat(splits, ignore_index=True).drop_duplicates().to_csv(
        output / "splits.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(summary_rows).to_csv(
        output / "metrics_summary.csv", index=False, lineterminator="\n"
    )


def save_comparison_figure(metrics: pd.DataFrame, dataset_name: str, path: Path) -> None:
    primary_task = primary_specification(dataset_name)[0]
    selected = metrics.loc[metrics["task"] == primary_task].copy()
    labels = selected["feature_set"] + "\n" + selected["model"]
    positions = np.arange(len(selected))
    errors = selected["auroc_sd"].fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(max(8, len(selected) * 1.2), 5.2))
    colors = ["#33658A" if value == "logistic_l2" else "#F6AE2D" for value in selected["model"]]
    ax.bar(positions, selected["auroc_mean"], yerr=errors, color=colors, capsize=4)
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    ax.set_ylim(0.30, 1.01)
    ax.set_ylabel("AUROC media (barra: SD entre repeticiones)")
    ax.set_title(f"Benchmark cuantitativo: {primary_task}")
    ax.axhline(0.5, color="0.5", linestyle="--", linewidth=1)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    labels = [column.replace("_", " ") for column in columns]
    lines = ["| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame[columns].itertuples(index=False, name=None):
        values = [f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.repeats is not None:
        config["validation"]["repeats"] = args.repeats
    if args.bootstrap is not None:
        config["validation"]["bootstrap_replicates"] = args.bootstrap

    experiment_id = args.experiment_id or next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(f"Experiment output already exists: {output}")
    figures = output / "figures"
    figures.mkdir(parents=True)
    effective_config = {**config, "run": {"dataset": args.dataset}}
    (output / "config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")

    dataset = load_dataset(args.dataset, config)
    manifest = source_manifest(dataset.source_paths, ROOT)
    manifest.to_csv(output / "source_manifest.csv", index=False, lineterminator="\n")
    cohort_rows = []
    for task, labels in dataset.tasks.items():
        row = {
            "task": task,
            "participants": len(labels),
            "negative": int((labels == 0).sum()),
            "positive": int((labels == 1).sum()),
            "prevalence": float(labels.mean()),
        }
        if "WTMEC2YR" in dataset.frame:
            weights = dataset.frame["WTMEC2YR"].to_numpy(dtype=float)
            row["survey_weighted_prevalence"] = float(np.average(labels, weights=weights))
        cohort_rows.append(row)
    pd.DataFrame(cohort_rows).to_csv(output / "cohort_summary.csv", index=False, lineterminator="\n")

    all_predictions: list[pd.DataFrame] = []
    all_repeat_metrics: list[pd.DataFrame] = []
    all_fold_metrics: list[pd.DataFrame] = []
    all_splits: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    published = published_aurocs(args.dataset)
    task_names = list(dataset.tasks)
    total = len(task_names) * len(dataset.feature_sets) * len(config["models"])
    completed = 0

    for task_index, (task, labels) in enumerate(dataset.tasks.items()):
        task_seed = config["experiment"]["seed"] + task_index * 100_000
        for feature_set, feature_names in dataset.feature_sets.items():
            features = dataset.frame[feature_names]
            for model, settings in config["models"].items():
                predictions, fold_metrics, splits = repeated_nested_predictions(
                    features,
                    labels,
                    dataset.frame[dataset.id_column],
                    model,
                    settings,
                    task_seed,
                    config["validation"]["outer_folds"],
                    config["validation"]["inner_folds"],
                    config["validation"]["repeats"],
                )
                repeated = summarize_repeats(predictions)
                aggregate = aggregate_repeated_predictions(predictions)
                intervals = stratified_patient_bootstrap(
                    aggregate,
                    config["validation"]["bootstrap_replicates"],
                    task_seed,
                )
                keys = {"task": task, "feature_set": feature_set, "model": model}
                all_predictions.append(predictions.assign(**keys))
                all_repeat_metrics.append(repeated.assign(**keys))
                all_fold_metrics.append(fold_metrics.assign(**keys))
                all_splits.append(splits.assign(task=task))
                row = {
                    **keys,
                    "n": len(labels),
                    "positive": int(labels.sum()),
                    "features": len(feature_names),
                    "auroc_mean": repeated["auroc"].mean(),
                    "auroc_sd": repeated["auroc"].std(ddof=1),
                    "auroc_ci_low": intervals["auroc"]["ci_low"],
                    "auroc_ci_high": intervals["auroc"]["ci_high"],
                    "auprc_mean": repeated["auprc"].mean(),
                    "balanced_accuracy_mean": repeated["balanced_accuracy"].mean(),
                    "macro_f1_mean": repeated["macro_f1"].mean(),
                    "sensitivity_mean": repeated["sensitivity"].mean(),
                    "specificity_mean": repeated["specificity"].mean(),
                    "brier_mean": repeated["brier"].mean(),
                    "ece_mean": repeated["ece"].mean(),
                    "published_auroc": published.get((task, feature_set), np.nan),
                }
                summary_rows.append(row)
                completed += 1
                save_progress(output, all_predictions, all_repeat_metrics, all_fold_metrics, all_splits, summary_rows)
                write_json(output / "run_state.json", {"status": "running", "completed": completed, "total": total})
                print(f"[{completed}/{total}] {task} / {feature_set} / {model}: AUROC {row['auroc_mean']:.3f}", flush=True)

    metrics = pd.DataFrame(summary_rows)
    primary_task, primary_features, primary_model = primary_specification(args.dataset)
    primary = metrics.loc[
        (metrics["task"] == primary_task)
        & (metrics["feature_set"] == primary_features)
        & (metrics["model"] == primary_model)
    ].iloc[0]
    prediction_table = pd.concat(all_predictions, ignore_index=True)
    primary_predictions = prediction_table.loc[
        (prediction_table["task"] == primary_task)
        & (prediction_table["feature_set"] == primary_features)
        & (prediction_table["model"] == primary_model)
    ]
    primary_aggregate = aggregate_repeated_predictions(primary_predictions)
    primary_aggregate.to_csv(output / "predictions_primary_aggregate.csv", index=False, lineterminator="\n")
    save_evaluation_figures(primary_aggregate, figures)
    save_comparison_figure(metrics, args.dataset, figures / "quantitative_auroc_comparison.png")

    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    write_json(output / "run_state.json", {"status": "completed", "completed": total, "total": total})
    write_json(
        output / "metrics.json",
        {
            "primary": primary.to_dict(),
            "protocol": "docs/QUANTITATIVE_BENCHMARK_PROTOCOL.md",
            "reference": dataset.reference,
        },
    )

    task_table = metrics.loc[metrics["task"] == primary_task].sort_values(["feature_set", "model"])
    caveat = {
        "pswe_qus": "La referencia es histologia, pero la cohorte es pequena y toda la validacion es interna.",
        "rad23": "El archivo contiene 371 positivos y 211 negativos para PDFF >=5%, distinto de 364/218 descrito en Figshare.",
        "nhanes": "CAP es un sustituto de imagen y no equivale a diagnostico histologico o clinico de MASLD.",
    }[args.dataset]
    summary = f"""# {experiment_id}: benchmark cuantitativo {dataset.name}

- Estado: completed
- Participantes: {len(dataset.frame)}
- Referencia: `{dataset.reference}`
- Validacion: {config['validation']['repeats']} repeticiones de {config['validation']['outer_folds']} folds
- Resultado primario: `{primary_task}` / `{primary_features}` / `{primary_model}`
- AUROC media: {primary['auroc_mean']:.3f} (SD {primary['auroc_sd']:.3f}; IC95% participante {primary['auroc_ci_low']:.3f}-{primary['auroc_ci_high']:.3f})
- Brier medio: {primary['brier_mean']:.3f}; ECE medio: {primary['ece_mean']:.3f}
- Duracion: {environment['runtime_seconds']:.1f} segundos

{caveat}

## Comparacion primaria

{markdown_table(task_table, ['feature_set', 'model', 'auroc_mean', 'auroc_sd', 'auroc_ci_low', 'auroc_ci_high', 'brier_mean', 'ece_mean', 'published_auroc'])}
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")

    commit, _ = git_revision()
    split_digest = __import__("hashlib").sha256((output / "splits.csv").read_bytes()).hexdigest()
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "quantitative_benchmark",
            "dataset": dataset.name,
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_digest,
            "primary_metric": "repeated_participant_auroc_mean",
            "primary_value": primary["auroc_mean"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"{config['validation']['repeats']}x{config['validation']['outer_folds']} nested calibration; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - benchmark cuantitativo {dataset.name}

- Estado: `completed`
- Referencia: `{dataset.reference}`; N={len(dataset.frame)}.
- Primario: `{primary_task}` / `{primary_features}` / `{primary_model}`.
- AUROC: {primary['auroc_mean']:.3f} (SD {primary['auroc_sd']:.3f}; IC95% {primary['auroc_ci_low']:.3f}-{primary['auroc_ci_high']:.3f}).
- Brier: {primary['brier_mean']:.3f}; ECE: {primary['ece_mean']:.3f}.
- Artefactos: `{str(output.relative_to(ROOT)).replace(chr(92), '/')}/`.
- Decision: conservar como benchmark independiente; no mezclar sus participantes ni su referencia con Byra.
""",
    )
    print(json.dumps({"experiment_id": experiment_id, "primary_auroc": primary["auroc_mean"]}, indent=2))


if __name__ == "__main__":
    main()
