from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from nafld_benchmark.evaluation import binary_metrics, stratified_patient_bootstrap
from nafld_benchmark.quantitative import file_sha256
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
    parser.add_argument("--seed", type=int, default=20260630)
    return parser.parse_args()


def agreement_metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    first = np.asarray(first, dtype=int)
    second = np.asarray(second, dtype=int)
    matrix = confusion_matrix(first, second, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "agreement": float((first == second).mean()),
        "cohen_kappa": float(cohen_kappa_score(first, second)),
        "positive_agreement": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else float("nan"),
        "negative_agreement": float(2 * tn / (2 * tn + fp + fn)) if 2 * tn + fp + fn else float("nan"),
        "first_positive_prevalence": float(first.mean()),
        "second_positive_prevalence": float(second.mean()),
    }


def bootstrap_agreement(first: np.ndarray, second: np.ndarray, replicates: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(replicates):
        indices = rng.integers(0, len(first), len(first))
        result = agreement_metrics(first[indices], second[indices])
        for key, value in result.items():
            samples.setdefault(key, []).append(value)
    point = agreement_metrics(first, second)
    return {
        key: {
            "value": point[key],
            "ci_low": float(np.nanpercentile(values, 2.5)),
            "ci_high": float(np.nanpercentile(values, 97.5)),
        }
        for key, values in samples.items()
    }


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
        "experiment": {"seed": args.seed, "bootstrap_replicates": args.bootstrap},
        "protocol": "docs/REFERENCE_RELIABILITY_PROTOCOL.md",
    }
    import yaml
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    nhanes_dir = ROOT / "datasets/raw/nhanes_iii_hguhs"
    primary_path = nhanes_dir / "HGUHS.xpt"
    second_path = nhanes_dir / "HGUHSSE.xpt"
    primary = pd.read_sas(primary_path, format="xport")[["SEQN", "GUPHSPFR"]]
    second = pd.read_sas(second_path, format="xport")[["SEQN", "GURHSPFR"]]
    paired = primary.merge(second, on="SEQN", how="inner", validate="one_to_one")
    paired = paired.loc[paired["GUPHSPFR"].isin([1, 2]) & paired["GURHSPFR"].isin([1, 2])].copy()
    paired["primary_positive"] = (paired["GUPHSPFR"] == 2).astype(int)
    paired["second_positive"] = (paired["GURHSPFR"] == 2).astype(int)
    paired.to_csv(output / "nhanes_iii_paired_readings.csv", index=False, lineterminator="\n")
    agreement = bootstrap_agreement(
        paired["primary_positive"].to_numpy(), paired["second_positive"].to_numpy(), args.bootstrap, args.seed
    )

    steato_path = ROOT / "datasets/raw/steato_score_2019/db_paper_UMB.xlsx"
    steato = pd.read_excel(steato_path)
    tasks = {
        "mrs_ge_5": (steato["gruppo"] == "PINA") & steato["Steato-score"].notna() & steato["fat_MRS"].notna(),
        "cap_ge_248": (steato["gruppo"] == "CHIA") & steato["Steato-score"].notna() & steato["CAP_B"].notna(),
        "cap_ge_274": (steato["gruppo"] == "CHIA") & steato["Steato-score"].notna() & steato["CAP_B"].notna(),
    }
    reference_columns = {"mrs_ge_5": ("fat_MRS", 5), "cap_ge_248": ("CAP_B", 248), "cap_ge_274": ("CAP_B", 274)}
    score_rows = []
    score_predictions = []
    for task, mask in tasks.items():
        reference_column, threshold = reference_columns[task]
        selected = steato.loc[mask, ["ID", "gruppo", "Steato-score", reference_column]].copy()
        selected["label"] = (selected[reference_column] >= threshold).astype(int)
        scores = selected["Steato-score"].to_numpy(dtype=float)
        probability_rank = pd.Series(scores).rank(method="average", pct=True).to_numpy()
        selected["probability"] = probability_rank
        selected["prediction"] = (probability_rank >= 0.5).astype(int)
        selected["patient_id"] = selected["ID"].map(lambda value: f"steato-{int(value):03d}")
        metrics = binary_metrics(selected["label"], selected["probability"], selected["prediction"])
        intervals = stratified_patient_bootstrap(
            selected[["patient_id", "label", "probability", "prediction"]], args.bootstrap, args.seed
        )
        correlation = spearmanr(selected["Steato-score"], selected[reference_column]).statistic
        score_rows.append(
            {
                "task": task,
                "reference_column": reference_column,
                "threshold": threshold,
                "n": len(selected),
                "positive": int(selected["label"].sum()),
                "auroc": metrics["auroc"],
                "auroc_ci_low": intervals["auroc"]["ci_low"],
                "auroc_ci_high": intervals["auroc"]["ci_high"],
                "auprc": metrics["auprc"],
                "spearman": float(correlation),
            }
        )
        score_predictions.append(selected.assign(task=task))
    score_frame = pd.DataFrame(score_rows)
    score_frame.to_csv(output / "steato_score_metrics.csv", index=False, lineterminator="\n")
    pd.concat(score_predictions, ignore_index=True).to_csv(
        output / "steato_score_predictions.csv", index=False, lineterminator="\n"
    )

    matrix = confusion_matrix(paired["primary_positive"], paired["second_positive"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center")
    ax.set_xticks([0, 1], ["Normal-leve", "Moderada-severa"])
    ax.set_yticks([0, 1], ["Normal-leve", "Moderada-severa"])
    ax.set(xlabel="Segunda lectura", ylabel="Primera lectura", title="Concordancia NHANES III")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figures / "nhanes_iii_reader_agreement.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    manifest = pd.DataFrame(
        [
            {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in [primary_path, second_path, steato_path]
        ]
    )
    manifest.to_csv(output / "source_manifest.csv", index=False, lineterminator="\n")
    metrics = {"nhanes_iii": {"paired_gradable": len(paired), **agreement}, "steato_score": score_rows}
    write_json(output / "metrics.json", metrics)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)

    mrs = score_frame.loc[score_frame["task"] == "mrs_ge_5"].iloc[0]
    summary = f"""# {experiment_id}: confiabilidad de referencias

- NHANES III: {len(paired)} pares gradables.
- Acuerdo primario-secundario: {agreement['agreement']['value']:.3f} (IC95% {agreement['agreement']['ci_low']:.3f}-{agreement['agreement']['ci_high']:.3f}).
- Kappa de Cohen: {agreement['cohen_kappa']['value']:.3f} (IC95% {agreement['cohen_kappa']['ci_low']:.3f}-{agreement['cohen_kappa']['ci_high']:.3f}).
- Steato-score frente a MRS >=5%: N={int(mrs['n'])}, AUROC {mrs['auroc']:.3f} (IC95% {mrs['auroc_ci_low']:.3f}-{mrs['auroc_ci_high']:.3f}).
- Duracion: {environment['runtime_seconds']:.1f} segundos.

La concordancia cuantifica variabilidad de lectura y Steato-score se evalua sin
reentrenamiento. Ninguno constituye validacion externa del modelo de pixeles.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    commit, _ = git_revision()
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "reference_reliability_audit",
            "dataset": "nhanes_iii+steato_score",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": "paired_by_seqn_and_separate_subcohorts",
            "primary_metric": "nhanes_reader_cohen_kappa",
            "primary_value": agreement["cohen_kappa"]["value"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Reader agreement plus published score audit; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - confiabilidad de referencias

- Estado: `completed`; NHANES III N={len(paired)} pares gradables.
- Acuerdo {agreement['agreement']['value']:.3f}; kappa {agreement['cohen_kappa']['value']:.3f}.
- Steato-score/MRS AUROC {mrs['auroc']:.3f} (IC95% {mrs['auroc_ci_low']:.3f}-{mrs['auroc_ci_high']:.3f}).
- Artefactos: `{str(output.relative_to(ROOT)).replace(chr(92), '/')}/`.
- Decision: conservar como auditoria de referencia, no como validacion del clasificador visual.
""",
    )


if __name__ == "__main__":
    main()
