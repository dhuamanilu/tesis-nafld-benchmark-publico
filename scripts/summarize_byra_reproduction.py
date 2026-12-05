from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
OUTPUT = ROOT / "experiments"

MODELS = [
    ("Inception-ResNet-v2 + SVM, frame minimo", "EXP-20260619-019"),
    ("Inception-ResNet-v2 + SVM, sector limpio", "EXP-20260619-020"),
    ("ResNet-18 ImageNet", "EXP-20260619-013"),
    ("ResNet-18 LUS+TCIA", "EXP-20260619-018"),
]


def main() -> None:
    rows = []
    for label, experiment in MODELS:
        metrics = json.loads((RESULTS / experiment / "metrics.json").read_text())
        rows.append(
            {
                "model": label,
                "experiment_id": experiment,
                "auroc": metrics["auroc"]["value"],
                "ci_low": metrics["auroc"]["ci_low"],
                "ci_high": metrics["auroc"]["ci_high"],
                "auprc": metrics["auprc"]["value"],
                "brier": metrics["brier"]["value"],
                "ece": metrics["ece"]["value"],
            }
        )
    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    table.to_csv(OUTPUT / "byra_reproduction_results.csv", index=False, lineterminator="\n")

    plotting = table.sort_values("auroc")
    figure, axis = plt.subplots(figsize=(9.2, 5.2))
    lower = plotting["auroc"] - plotting["ci_low"]
    upper = plotting["ci_high"] - plotting["auroc"]
    axis.errorbar(
        plotting["auroc"],
        plotting["model"],
        xerr=[lower, upper],
        fmt="o",
        color="#176B87",
        ecolor="#64A7A2",
        capsize=4,
        label="Experimentos actuales, IC95% bootstrap",
    )
    axis.errorbar(
        [0.977],
        ["Byra et al. 2018 publicado"],
        xerr=[[0.021], [0.021]],
        fmt="D",
        color="#B23A48",
        capsize=4,
        label="Valor publicado +/-0.021",
    )
    axis.axvline(0.5, color="0.65", linestyle="--", linewidth=1)
    axis.set(xlim=(0.5, 1.01), xlabel="AUROC a nivel paciente")
    axis.set_title("Reproduccion de Byra 2018 y benchmark interno")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figures = OUTPUT / "figures"
    figures.mkdir(exist_ok=True)
    figure.savefig(figures / "byra_reproduction_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    indexed = table.set_index("experiment_id")
    minimal = indexed.loc["EXP-20260619-019"]
    sector = indexed.loc["EXP-20260619-020"]
    hepatic = indexed.loc["EXP-20260619-018"]
    sensitivity = json.loads(
        (RESULTS / "EXP-20260619-020/paired_preprocessing_comparison.json").read_text()
    )
    markdown_rows = "\n".join(
        f"| {row.model} | {row.experiment_id} | {row.auroc:.3f} "
        f"({row.ci_low:.3f}-{row.ci_high:.3f}) | {row.auprc:.3f} | "
        f"{row.brier:.3f} | {row.ece:.3f} |"
        for row in table.itertuples()
    )
    text = f"""# Reproduccion de Byra 2018

Fecha: 2026-06-19

| Modelo | Experimento | AUROC (IC95%) | AUPRC | Brier | ECE |
| --- | --- | --- | --- | --- | --- |
{markdown_rows}
| Byra et al. 2018 publicado | literatura | 0.977 +/-0.021 | n/r | n/r | n/r |

## Resultado directo

La reproduccion compatible con frame minimo obtuvo AUROC {minimal.auroc:.3f};
la sensibilidad con sector limpio obtuvo {sector.auroc:.3f}. El cambio pareado
fue {sensitivity['auroc_difference']:+.3f}, IC95%
{sensitivity['ci_low']:+.3f} a {sensitivity['ci_high']:+.3f}; el intervalo
incluye cero. El mejor Inception queda {0.977 - sector.auroc:.3f} por debajo del
valor publicado, sin acceso a sus predicciones para una comparacion pareada.

No se confirma la reproduccion cuantitativa de 0.977. La arquitectura y la
cohorte coinciden, pero el articulo no publica codigo, crop exacto, grilla SVM,
formula de escalado ni hash de pesos. La variante `timm` usa pesos convertidos
`tf_in1k`, registrados por SHA-256. Estas ambiguedades impiden atribuir la
brecha a una sola causa.

## Posicion del benchmark

El mejor resultado interno sigue siendo ResNet-18 LUS+TCIA, AUROC
{hepatic.auroc:.3f} (IC95% {hepatic.ci_low:.3f}-{hepatic.ci_high:.3f}). Supera
al Inception sectorial en +{hepatic.auroc - sector.auroc:.3f}; la comparacion
pareada guardada da delta Inception menos ResNet hepatico -0.122, IC95%
-0.218 a -0.042. Aun asi, el efecto del preentrenamiento hepatico frente a
ImageNet incluye cero y toda la seleccion ocurre en una cohorte de 55
pacientes.

Decision: presentar la reproduccion negativa completa y usar el ResNet
congelado solo como hipotesis primaria para validacion externa. Hasta obtener
Saudi, BEHSOF o una cohorte local prospectiva bloqueada antes de inferencia,
el trabajo es un benchmark retrospectivo fuerte, no SOTA clinico.
"""
    (OUTPUT / "BYRA_REPRODUCTION_RESULTS.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
