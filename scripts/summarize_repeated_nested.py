from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from nafld_benchmark.splits import split_hash


ROOT = Path(__file__).resolve().parents[1]
REPEATS = [
    (20260619, "EXP-20260619-013", "EXP-20260620-008"),
    (20260620, "EXP-20260620-010", "EXP-20260620-011"),
    (20260621, "EXP-20260620-012", "EXP-20260620-013"),
]


def experiment_metrics(experiment_id: str) -> dict:
    path = ROOT / "experiments/results" / experiment_id / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def paired_delta(reference_id: str, candidate_id: str) -> tuple[float, float]:
    base = ROOT / "experiments/results"
    reference = pd.read_csv(base / reference_id / "predictions_patient.csv")
    candidate = pd.read_csv(base / candidate_id / "predictions_patient.csv")
    paired = reference[["patient_id", "label", "probability"]].merge(
        candidate[["patient_id", "label", "probability"]],
        on=["patient_id", "label"],
        suffixes=("_imagenet", "_segmentation"),
        validate="one_to_one",
    )
    auroc_delta = roc_auc_score(paired.label, paired.probability_segmentation) - roc_auc_score(
        paired.label, paired.probability_imagenet
    )
    brier_delta = brier_score_loss(
        paired.label, paired.probability_segmentation
    ) - brier_score_loss(paired.label, paired.probability_imagenet)
    return float(auroc_delta), float(brier_delta)


def main() -> None:
    rows = []
    for repeat, (seed, imagenet_id, segmentation_id) in enumerate(REPEATS, start=1):
        imagenet = experiment_metrics(imagenet_id)
        segmentation = experiment_metrics(segmentation_id)
        imagenet_splits = pd.read_csv(
            ROOT / "experiments/results" / imagenet_id / "splits.csv"
        )
        segmentation_splits = pd.read_csv(
            ROOT / "experiments/results" / segmentation_id / "splits.csv"
        )
        imagenet_hash = split_hash(imagenet_splits)
        segmentation_hash = split_hash(segmentation_splits)
        if imagenet_hash != segmentation_hash:
            raise ValueError(f"Mismatched paired splits for seed {seed}")
        auroc_delta, brier_delta = paired_delta(imagenet_id, segmentation_id)
        rows.append(
            {
                "repeat": repeat,
                "seed": seed,
                "split_hash": imagenet_hash,
                "imagenet_experiment": imagenet_id,
                "segmentation_experiment": segmentation_id,
                "imagenet_auroc": imagenet["auroc"]["value"],
                "segmentation_auroc": segmentation["auroc"]["value"],
                "auroc_delta_segmentation_minus_imagenet": auroc_delta,
                "imagenet_brier": imagenet["brier"]["value"],
                "segmentation_brier": segmentation["brier"]["value"],
                "brier_delta_segmentation_minus_imagenet": brier_delta,
                "imagenet_ece": imagenet["ece"]["value"],
                "segmentation_ece": segmentation["ece"]["value"],
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(
        ROOT / "experiments/repeated_nested_sensitivity.csv",
        index=False,
        lineterminator="\n",
    )

    summary = {}
    for column in [
        "imagenet_auroc",
        "segmentation_auroc",
        "auroc_delta_segmentation_minus_imagenet",
        "imagenet_brier",
        "segmentation_brier",
        "brier_delta_segmentation_minus_imagenet",
    ]:
        values = frame[column].to_numpy(dtype=float)
        summary[column] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    summary["repeats"] = len(frame)
    summary["patients_per_repeat"] = 55
    summary["seeds"] = frame.seed.tolist()
    (ROOT / "experiments/repeated_nested_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_figure(frame)
    save_markdown(frame, summary)


def save_figure(frame: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.5))
    positions = np.arange(len(frame))
    for index, row in frame.iterrows():
        axes[0].plot(
            [0, 1],
            [row.imagenet_auroc, row.segmentation_auroc],
            marker="o",
            color=f"C{index}",
            label=f"Seed {row.seed}",
        )
    axes[0].set_xticks([0, 1], ["ImageNet", "Segmentacion"])
    axes[0].set(ylabel="AUROC paciente", ylim=(0.82, 0.91), title="AUROC por repeticion")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="0.45", linestyle="--")
    axes[1].scatter(positions, frame.auroc_delta_segmentation_minus_imagenet, s=60)
    axes[1].set_xticks(positions, [f"R{value}" for value in frame.repeat])
    axes[1].set(
        xlabel="Repeticion",
        ylabel="Delta AUROC",
        ylim=(-0.02, 0.025),
        title="Segmentacion menos ImageNet",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle("Sensibilidad anidada repetida en Byra")
    figure.tight_layout()
    output = ROOT / "experiments/figures"
    output.mkdir(exist_ok=True)
    figure.savefig(output / "repeated_nested_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_markdown(frame: pd.DataFrame, summary: dict) -> None:
    rows = "\n".join(
        f"| {row.repeat} | {row.seed} | {row.imagenet_auroc:.3f} | {row.segmentation_auroc:.3f} | {row.auroc_delta_segmentation_minus_imagenet:+.3f} | {row.imagenet_brier:.3f} | {row.segmentation_brier:.3f} |"
        for row in frame.itertuples()
    )
    image = summary["imagenet_auroc"]
    segment = summary["segmentation_auroc"]
    delta = summary["auroc_delta_segmentation_minus_imagenet"]
    text = f"""# Sensibilidad anidada repetida

| Repeticion | Seed | AUROC ImageNet | AUROC segmentacion | Delta AUROC | Brier ImageNet | Brier segmentacion |
| --- | --- | --- | --- | --- | --- | --- |
{rows}

- ImageNet: AUROC medio {image['mean']:.3f}, SD {image['sample_sd']:.3f}, rango {image['min']:.3f}-{image['max']:.3f}.
- Segmentacion: AUROC medio {segment['mean']:.3f}, SD {segment['sample_sd']:.3f}, rango {segment['min']:.3f}-{segment['max']:.3f}.
- Delta segmentacion menos ImageNet: media {delta['mean']:+.3f}, SD {delta['sample_sd']:.3f}, rango {delta['min']:+.3f} a {delta['max']:+.3f}.

Las repeticiones reutilizan los mismos 55 pacientes y no son cohortes
independientes. La media describe sensibilidad al split; no sustituye el IC
por paciente ni una validacion externa. El cambio de signo del delta y su
magnitud pequena apoyan compatibilidad interna, no superioridad demostrada.
"""
    (ROOT / "experiments/REPEATED_NESTED_RESULTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
