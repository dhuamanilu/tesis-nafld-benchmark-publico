from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    registry = pd.read_csv(ROOT / "experiments" / "registry.csv")
    rows = []
    for record in registry.itertuples():
        artifact = ROOT / str(record.artifact_dir)
        if record.dataset != "byra_2018" or not (artifact / "metrics.json").exists():
            continue
        config = yaml.safe_load((artifact / "config.yaml").read_text(encoding="utf-8"))
        if "run" not in config or not {"feature", "model"}.issubset(config["run"]):
            continue
        metrics = json.loads((artifact / "metrics.json").read_text(encoding="utf-8"))
        environment = json.loads(
            (artifact / "environment.json").read_text(encoding="utf-8")
        )
        rows.append(
            {
                "experiment_id": record.experiment_id,
                "feature": config["run"]["feature"],
                "model": config["run"]["model"],
                "auroc": metrics["auroc"]["value"],
                "auroc_ci_low": metrics["auroc"]["ci_low"],
                "auroc_ci_high": metrics["auroc"]["ci_high"],
                "auprc": metrics["auprc"]["value"],
                "brier": metrics["brier"]["value"],
                "ece": metrics["ece"]["value"],
                "runtime_seconds": environment.get("runtime_seconds"),
            }
        )
    results = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    results.to_csv(
        ROOT / "experiments" / "classical_results.csv", index=False, lineterminator="\n"
    )
    save_figure(results)
    save_summary(results)


def save_figure(results: pd.DataFrame) -> None:
    labels = [f"{row.feature} + {row.model}" for row in results.itertuples()]
    lower = results["auroc"] - results["auroc_ci_low"]
    upper = results["auroc_ci_high"] - results["auroc"]
    colors = {
        "lbp": "#1f77b4",
        "hog": "#d95f02",
        "radiomics": "#2ca02c",
        "combined": "#6a3d9a",
    }
    fig, ax = plt.subplots(figsize=(9, 7))
    positions = range(len(results))
    for position, row, low, high in zip(positions, results.itertuples(), lower, upper):
        ax.errorbar(
            row.auroc,
            position,
            xerr=[[low], [high]],
            fmt="o",
            markersize=7,
            capsize=3,
            color=colors[row.feature],
        )
    ax.axvline(0.5, color="0.5", linestyle="--", linewidth=1)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.02)
    ax.set_xlabel("AUROC a nivel paciente (IC95% bootstrap)")
    ax.set_title("Benchmark clasico en Byra 2018")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output = ROOT / "experiments" / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "classical_auroc_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary(results: pd.DataFrame) -> None:
    best = results.iloc[0]
    table = results.copy()
    for column in ["auroc", "auroc_ci_low", "auroc_ci_high", "auprc", "brier", "ece"]:
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    table["runtime_seconds"] = table["runtime_seconds"].map(
        lambda value: "n/r" if pd.isna(value) else f"{value:.1f}"
    )
    markdown = markdown_table(table)
    best_name = f"{best.feature} + {best.model}"
    text = f"""# Resultados de la bateria clasica

Fecha: 2026-06-19

Se ejecutaron 12 combinaciones sobre el mismo split externo de cinco folds por
paciente (`db826a4409aaef15cc72f83f489edae20fbc5e1f471d70b2f65797b1f2190846`).
Cada resultado usa seleccion interna, calibracion Platt sin test y 2,000
replicas bootstrap a nivel paciente.

El mejor AUROC observado fue {best.auroc:.3f} para `{best_name}`, con IC95%
{best.auroc_ci_low:.3f}-{best.auroc_ci_high:.3f}.
Esto no demuestra superioridad estadistica: los intervalos son amplios y se
solapan. HOG y la concatenacion aumentaron mucho la dimensionalidad sin superar
LBP, mientras la radiomica aislada quedo cerca de azar en dos clasificadores.

{markdown}

## Interpretacion adversarial

- Hay solo 55 unidades estadisticas; las 550 imagenes no son 550 pacientes.
- El mejor fold y el peor fold difieren mucho, por lo que un split unico habria
  permitido reportar casi cualquier historia.
- La AUPRC alta esta influida por la prevalencia positiva de 38/55.
- La calibracion y los IC hacen el resultado mas defendible, pero no sustituyen
  una cohorte externa.
- Estos resultados son baselines retrospectivos, no rendimiento clinico.
"""
    (ROOT / "experiments" / "CLASSICAL_RESULTS.md").write_text(text, encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
