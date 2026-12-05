from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "ResNet-18 ImageNet": "EXP-20260619-013",
    "EfficientNet-B0 ImageNet": "EXP-20260619-014",
    "MobileNetV3-S ImageNet": "EXP-20260619-015",
    "ResNet-18 LUS piloto+TCIA": "EXP-20260619-018",
    "ResNet-18 LUS completo": "EXP-20260620-002",
    "ResNet-18 LUS completo+TCIA": "EXP-20260620-003",
    "ResNet-18 LUS ROI-SSL": "EXP-20260620-007",
    "ResNet-18 LUS segmentacion": "EXP-20260620-008",
    "ResNet-18 LUS SSL+segmentacion": "EXP-20260620-009",
}


def paired_comparison(
    reference_id: str,
    candidate_id: str,
    replicates: int = 5000,
    seed: int = 20260620,
) -> tuple[dict, list[float]]:
    reference = pd.read_csv(
        ROOT / f"experiments/results/{reference_id}/predictions_patient.csv"
    )
    candidate = pd.read_csv(
        ROOT / f"experiments/results/{candidate_id}/predictions_patient.csv"
    )
    paired = reference[["patient_id", "label", "probability"]].merge(
        candidate[["patient_id", "label", "probability"]],
        on=["patient_id", "label"],
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    rng = np.random.default_rng(seed)
    groups = [group.reset_index(drop=True) for _, group in paired.groupby("label")]
    auroc_samples, brier_samples = [], []
    for _ in range(replicates):
        sample = pd.concat(
            [group.iloc[rng.integers(0, len(group), len(group))] for group in groups],
            ignore_index=True,
        )
        labels = sample.label.to_numpy()
        auroc_samples.append(
            roc_auc_score(labels, sample.probability_candidate)
            - roc_auc_score(labels, sample.probability_reference)
        )
        brier_samples.append(
            brier_score_loss(labels, sample.probability_candidate)
            - brier_score_loss(labels, sample.probability_reference)
        )
    summary = {
        "reference_experiment": reference_id,
        "candidate_experiment": candidate_id,
        "auroc_difference": float(
            roc_auc_score(paired.label, paired.probability_candidate)
            - roc_auc_score(paired.label, paired.probability_reference)
        ),
        "auroc_ci_low": float(np.percentile(auroc_samples, 2.5)),
        "auroc_ci_high": float(np.percentile(auroc_samples, 97.5)),
        "brier_difference": float(
            brier_score_loss(paired.label, paired.probability_candidate)
            - brier_score_loss(paired.label, paired.probability_reference)
        ),
        "brier_ci_low": float(np.percentile(brier_samples, 2.5)),
        "brier_ci_high": float(np.percentile(brier_samples, 97.5)),
        "probability_candidate_better": float(np.mean(np.asarray(auroc_samples) > 0)),
        "bootstrap_replicates": replicates,
        "n_patients": len(paired),
    }
    return summary, auroc_samples


def main() -> None:
    rows = []
    for name, experiment_id in EXPERIMENTS.items():
        base = ROOT / "experiments/results" / experiment_id
        metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "model": name,
                "experiment_id": experiment_id,
                "auroc": metrics["auroc"]["value"],
                "auroc_ci_low": metrics["auroc"]["ci_low"],
                "auroc_ci_high": metrics["auroc"]["ci_high"],
                "auprc": metrics["auprc"]["value"],
                "brier": metrics["brier"]["value"],
                "ece": metrics["ece"]["value"],
            }
        )
    results = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    results.to_csv(
        ROOT / "experiments/transfer_results.csv", index=False, lineterminator="\n"
    )

    specs = {
        "pilot_minus_imagenet": ("EXP-20260619-013", "EXP-20260619-018"),
        "full_minus_imagenet": ("EXP-20260619-013", "EXP-20260620-002"),
        "full_tcia_minus_full": ("EXP-20260620-002", "EXP-20260620-003"),
        "pilot_minus_full_tcia": ("EXP-20260620-003", "EXP-20260619-018"),
        "ssl_minus_imagenet": ("EXP-20260619-013", "EXP-20260620-007"),
        "segmentation_minus_imagenet": ("EXP-20260619-013", "EXP-20260620-008"),
        "multitask_minus_imagenet": ("EXP-20260619-013", "EXP-20260620-009"),
        "segmentation_minus_full_views": ("EXP-20260620-002", "EXP-20260620-008"),
        "segmentation_minus_ssl": ("EXP-20260620-007", "EXP-20260620-008"),
        "multitask_minus_segmentation": ("EXP-20260620-008", "EXP-20260620-009"),
        "pilot_minus_segmentation": ("EXP-20260620-008", "EXP-20260619-018"),
    }
    comparisons = {}
    histogram_samples = []
    for name, (reference, candidate) in specs.items():
        summary, samples = paired_comparison(reference, candidate)
        comparisons[name] = summary
        if name == "segmentation_minus_imagenet":
            histogram_samples = samples
    (ROOT / "experiments/transfer_paired_comparisons.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8"
    )
    # Preserve the original single-comparison artifact for existing references.
    (ROOT / "experiments/transfer_paired_comparison.json").write_text(
        json.dumps(comparisons["pilot_minus_imagenet"], indent=2), encoding="utf-8"
    )
    save_figures(results, histogram_samples)
    save_summary(results, comparisons)


def save_figures(results: pd.DataFrame, differences: list[float]) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 7.0))
    positions = np.arange(len(results))
    lower = results.auroc - results.auroc_ci_low
    upper = results.auroc_ci_high - results.auroc
    axis.errorbar(
        results.auroc, positions, xerr=[lower, upper], fmt="o", capsize=4
    )
    axis.set_yticks(positions, results.model)
    axis.invert_yaxis()
    axis.axvline(0.5, color="0.5", linestyle="--")
    axis.set(
        xlabel="AUROC paciente (IC95% bootstrap)",
        title="Transferencia en Byra 2018",
        xlim=(0.5, 1.01),
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    output = ROOT / "experiments/figures"
    output.mkdir(exist_ok=True)
    figure.savefig(
        output / "transfer_auroc_comparison.png", dpi=200, bbox_inches="tight"
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.hist(differences, bins=30, color="#2a6f97", alpha=0.85)
    axis.axvline(0, color="0.3", linestyle="--")
    axis.set(
        xlabel="Diferencia AUROC: segmentacion LUS - ImageNet",
        ylabel="Replicas",
        title="Bootstrap pareado del objetivo anatomico",
    )
    figure.tight_layout()
    figure.savefig(
        output / "hepatic_vs_imagenet_paired_bootstrap.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    scale = pd.DataFrame(
        {
            "subjects": [0, 210, 2415, 2415],
            "auroc": [
                results.set_index("experiment_id").loc["EXP-20260619-013", "auroc"],
                results.set_index("experiment_id").loc["EXP-20260619-018", "auroc"],
                results.set_index("experiment_id").loc["EXP-20260620-002", "auroc"],
                results.set_index("experiment_id").loc["EXP-20260620-003", "auroc"],
            ],
            "label": ["ImageNet", "Piloto+TCIA", "Completo", "Completo+TCIA"],
        }
    )
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    label_offsets = {
        "Completo": (10, 12),
        "Completo+TCIA": (10, -18),
    }
    for row in scale.itertuples():
        axis.scatter(row.subjects, row.auroc, s=65)
        axis.annotate(
            row.label,
            (row.subjects, row.auroc),
            xytext=label_offsets.get(row.label, (6, 6)),
            textcoords="offset points",
        )
    axis.set(
        xlabel="Sujetos LUS usados en preentrenamiento",
        ylabel="AUROC Byra",
        title="Escala LUS y transferencia a esteatosis",
        ylim=(0.75, 0.95),
        xlim=(-100, 2850),
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "lus_scale_vs_byra_auroc.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    focused_ids = [
        "EXP-20260619-013",
        "EXP-20260620-002",
        "EXP-20260620-007",
        "EXP-20260620-008",
        "EXP-20260620-009",
    ]
    focused = results.set_index("experiment_id").loc[focused_ids].reset_index()
    figure, axis = plt.subplots(figsize=(8.6, 4.8))
    positions = np.arange(len(focused))
    axis.errorbar(
        focused.auroc,
        positions,
        xerr=[focused.auroc - focused.auroc_ci_low, focused.auroc_ci_high - focused.auroc],
        fmt="o",
        capsize=4,
        color="#245b78",
    )
    labels = ["ImageNet", "Vistas", "ROI-SSL", "Segmentacion", "SSL+segmentacion"]
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.axvline(
        float(focused.loc[focused.experiment_id == "EXP-20260619-013", "auroc"].iloc[0]),
        color="0.45",
        linestyle="--",
    )
    axis.set(
        xlabel="AUROC paciente (IC95% bootstrap)",
        title="Objetivo auxiliar LUS y transferencia a Byra",
        xlim=(0.5, 1.01),
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        output / "lus_pretext_objective_transfer.png", dpi=200, bbox_inches="tight"
    )
    plt.close(figure)


def save_summary(results: pd.DataFrame, comparisons: dict) -> None:
    rows = "\n".join(
        f"| {row.model} | {row.auroc:.3f} ({row.auroc_ci_low:.3f}-{row.auroc_ci_high:.3f}) | {row.auprc:.3f} | {row.brier:.3f} | {row.ece:.3f} |"
        for row in results.itertuples()
    )
    pilot = comparisons["pilot_minus_imagenet"]
    full = comparisons["full_minus_imagenet"]
    tcia = comparisons["full_tcia_minus_full"]
    pilot_full = comparisons["pilot_minus_full_tcia"]
    ssl = comparisons["ssl_minus_imagenet"]
    segmentation = comparisons["segmentation_minus_imagenet"]
    multitask = comparisons["multitask_minus_imagenet"]
    segmentation_views = comparisons["segmentation_minus_full_views"]
    segmentation_ssl = comparisons["segmentation_minus_ssl"]
    multitask_segmentation = comparisons["multitask_minus_segmentation"]
    pilot_segmentation = comparisons["pilot_minus_segmentation"]
    text = f"""# Resultados de transferencia y preentrenamiento hepatico

| Modelo | AUROC (IC95%) | AUPRC | Brier | ECE |
| --- | --- | --- | --- | --- |
{rows}

## Comparaciones pareadas

- Piloto LUS+TCIA menos ImageNet: {pilot['auroc_difference']:+.3f}, IC95%
  {pilot['auroc_ci_low']:+.3f} a {pilot['auroc_ci_high']:+.3f}.
- LUS completo menos ImageNet: {full['auroc_difference']:+.3f}, IC95%
  {full['auroc_ci_low']:+.3f} a {full['auroc_ci_high']:+.3f}.
- LUS completo+TCIA menos LUS completo: {tcia['auroc_difference']:+.3f},
  IC95% {tcia['auroc_ci_low']:+.3f} a {tcia['auroc_ci_high']:+.3f}.
- Piloto LUS+TCIA menos LUS completo+TCIA: {pilot_full['auroc_difference']:+.3f},
  IC95% {pilot_full['auroc_ci_low']:+.3f} a {pilot_full['auroc_ci_high']:+.3f}.
- ROI-SSL menos ImageNet: {ssl['auroc_difference']:+.3f}, IC95%
  {ssl['auroc_ci_low']:+.3f} a {ssl['auroc_ci_high']:+.3f}.
- Segmentacion menos ImageNet: {segmentation['auroc_difference']:+.3f}, IC95%
  {segmentation['auroc_ci_low']:+.3f} a {segmentation['auroc_ci_high']:+.3f};
  delta Brier {segmentation['brier_difference']:+.3f}, IC95%
  {segmentation['brier_ci_low']:+.3f} a {segmentation['brier_ci_high']:+.3f}.
- Multitarea menos ImageNet: {multitask['auroc_difference']:+.3f}, IC95%
  {multitask['auroc_ci_low']:+.3f} a {multitask['auroc_ci_high']:+.3f}.
- Segmentacion menos clasificacion de vistas completa:
  {segmentation_views['auroc_difference']:+.3f}, IC95%
  {segmentation_views['auroc_ci_low']:+.3f} a {segmentation_views['auroc_ci_high']:+.3f}.
- Segmentacion menos ROI-SSL: {segmentation_ssl['auroc_difference']:+.3f}, IC95%
  {segmentation_ssl['auroc_ci_low']:+.3f} a {segmentation_ssl['auroc_ci_high']:+.3f}.
- Multitarea menos segmentacion: {multitask_segmentation['auroc_difference']:+.3f},
  IC95% {multitask_segmentation['auroc_ci_low']:+.3f} a
  {multitask_segmentation['auroc_ci_high']:+.3f}.
- Piloto LUS+TCIA menos segmentacion: {pilot_segmentation['auroc_difference']:+.3f},
  IC95% {pilot_segmentation['auroc_ci_low']:+.3f} a
  {pilot_segmentation['auroc_ci_high']:+.3f}.

## Interpretacion

Usar las 10,507 imagenes de los 2,415 sujetos mejoro la clasificacion de vistas
LUS de balanced accuracy 0.850 a 0.877, pero no mejoro la transferencia a
esteatosis: AUROC 0.820 sin TCIA y 0.817 con TCIA, frente a 0.868 de ImageNet.
El efecto TCIA fue practicamente nulo. El piloto de 210 sujetos conserva el
mejor AUROC observado, 0.921, pero esto no demuestra que menos datos sean
mejores en general: indica transferencia negativa de la tarea supervisada de
vistas cuando se escala bajo esta configuracion, junto con alta incertidumbre
por solo 55 pacientes Byra.

El nuevo bloque uso las 10,507 imagenes y sus anotaciones: ROI-SSL alcanzo
AUROC 0.842; segmentacion hepatica, 0.873; y multitarea con pesos 1:1, 0.735.
Segmentacion fue el unico objetivo completo que igualo aproximadamente ImageNet
y tambien mejoro Brier/ECE en el punto estimado. Sin embargo, su diferencia de
AUROC frente a ImageNet es pequena y se interpreta con su IC pareado, no como
superioridad confirmada. La multitarea muestra que combinar objetivos no mejora
automaticamente la transferencia y puede producir interferencia negativa.

Decision: conservar el piloto 0.921 como mejor resultado exploratorio y no
reemplazar el modelo externo congelado. Segmentacion queda como candidato
metodologicamente mas estable del corpus completo, pero requiere confirmacion
en una cohorte externa sin reajuste. No se modifican pesos, epocas ni
arquitecturas despues de observar Byra.
"""
    (ROOT / "experiments/TRANSFER_RESULTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
