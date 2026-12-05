from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "experiments/registry.csv"


def artifact_for(registry: pd.DataFrame, family: str, dataset: str | None = None) -> Path:
    selected = registry.loc[(registry["family"] == family) & (registry["status"] == "completed")]
    if dataset is not None:
        selected = selected.loc[selected["dataset"] == dataset]
    if selected.empty:
        suffix = f" / {dataset}" if dataset else ""
        raise RuntimeError(f"Missing completed experiment: {family}{suffix}")
    return ROOT / selected.iloc[-1]["artifact_dir"]


def fmt(value: float) -> str:
    return f"{float(value):.3f}"


def markdown_table(frame: pd.DataFrame, columns: list[str], labels: list[str] | None = None) -> str:
    labels = labels or columns
    lines = ["| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame[columns].itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def quantitative_primary(registry: pd.DataFrame) -> pd.DataFrame:
    specifications = {
        "pswe_qus_histology_82": ("steatosis_ge_1", "all_quantitative", "random_forest"),
        "rad23_0341_quant_us": ("pdff_ge_5", "all_three", "logistic_l2"),
        "nhanes_2017_2018_cap_surrogate": ("cap_ge_274", "clinical_core", "logistic_l2"),
    }
    rows = []
    for dataset, (task, features, model) in specifications.items():
        artifact = artifact_for(registry, "quantitative_benchmark", dataset)
        metrics = pd.read_csv(artifact / "metrics_summary.csv")
        selected = metrics.loc[
            (metrics["task"] == task)
            & (metrics["feature_set"] == features)
            & (metrics["model"] == model)
        ].iloc[0]
        rows.append(
            {
                "dataset": dataset,
                "task": task,
                "reference": {"pswe_qus_histology_82": "Histologia", "rad23_0341_quant_us": "MRI-PDFF", "nhanes_2017_2018_cap_surrogate": "CAP sustituto"}[dataset],
                "n": int(selected["n"]),
                "model": model,
                "auroc": selected["auroc_mean"],
                "auroc_sd": selected["auroc_sd"],
                "ci_low": selected["auroc_ci_low"],
                "ci_high": selected["auroc_ci_high"],
                "brier": selected["brier_mean"],
                "ece": selected["ece_mean"],
                "artifact_dir": str(artifact.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    return pd.DataFrame(rows)


def visual_results(registry: pd.DataFrame) -> pd.DataFrame:
    ids = [
        "EXP-20260619-001", "EXP-20260619-013", "EXP-20260619-014",
        "EXP-20260619-015", "EXP-20260619-018", "EXP-20260619-020",
        "EXP-20260620-008",
    ]
    labels = {
        "EXP-20260619-001": "LBP + SVM",
        "EXP-20260619-013": "ResNet-18 ImageNet",
        "EXP-20260619-014": "EfficientNet-B0 ImageNet",
        "EXP-20260619-015": "MobileNetV3-Small ImageNet",
        "EXP-20260619-018": "ResNet-18 LUS+TCIA piloto",
        "EXP-20260619-020": "Inception-ResNet-v2 + SVM",
        "EXP-20260620-008": "ResNet-18 LUS-segmentacion",
    }
    rows = []
    for experiment_id in ids:
        registry_row = registry.loc[registry["experiment_id"] == experiment_id].iloc[0]
        artifact = ROOT / registry_row["artifact_dir"]
        metrics = json.loads((artifact / "metrics.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment_id": experiment_id,
                "model": labels[experiment_id],
                "auroc": metrics["auroc"]["value"],
                "ci_low": metrics["auroc"]["ci_low"],
                "ci_high": metrics["auroc"]["ci_high"],
                "brier": metrics["brier"]["value"],
                "ece": metrics["ece"]["value"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    registry = pd.read_csv(REGISTRY)
    quantitative = quantitative_primary(registry)
    quantitative_artifacts = {
        row.dataset: ROOT / row.artifact_dir for row in quantitative.itertuples()
    }
    explainability_artifact = artifact_for(registry, "explainability_artifact_audit")
    robustness_artifact = artifact_for(registry, "robustness_calibration_cost_audit")
    geometry_artifact = artifact_for(registry, "artifact_geometry_control")
    reliability_artifact = artifact_for(registry, "reference_reliability_audit")
    explainability = json.loads((explainability_artifact / "metrics.json").read_text(encoding="utf-8"))
    robustness = json.loads((robustness_artifact / "metrics.json").read_text(encoding="utf-8"))
    geometry = json.loads((geometry_artifact / "metrics.json").read_text(encoding="utf-8"))["primary"]
    reliability = json.loads((reliability_artifact / "metrics.json").read_text(encoding="utf-8"))
    visual = visual_results(registry)

    master_rows = []
    for row in visual.itertuples():
        master_rows.append(
            {
                "domain": "B-mode visual",
                "dataset": "Byra 2018",
                "reference": "Biopsia",
                "task": "Esteatosis binaria",
                "model": row.model,
                "n": 55,
                "metric": "AUROC",
                "value": row.auroc,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "caveat": "Validacion interna por paciente",
            }
        )
    for row in quantitative.itertuples():
        master_rows.append(
            {
                "domain": "Cuantitativo/tabular",
                "dataset": row.dataset,
                "reference": row.reference,
                "task": row.task,
                "model": row.model,
                "n": row.n,
                "metric": "AUROC repetida media",
                "value": row.auroc,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
                "caveat": "Cohorte separada; no validacion del modelo visual",
            }
        )
    master = pd.DataFrame(master_rows)
    master.to_csv(ROOT / "experiments/thesis_master_results.csv", index=False, lineterminator="\n")

    primary_xai = explainability["models"]["FROZEN-20260619-001"]
    primary_robustness = robustness["primary"]
    artifact_patient = pd.read_csv(explainability_artifact / "artifact_sensitivity_by_patient.csv")
    outside = artifact_patient.loc[
        (artifact_patient["frozen_id"] == "FROZEN-20260619-001")
        & (artifact_patient["perturbation"] == "outside_white"),
        "absolute_probability_delta",
    ].mean()
    artifact_summary = artifact_patient.groupby(["frozen_id", "perturbation"], as_index=False).agg(
        delta_mean=("absolute_probability_delta", "mean"),
        delta_median=("absolute_probability_delta", "median"),
    )
    errors = pd.read_csv(explainability_artifact / "oof_error_analysis.csv")
    error_summary = (
        errors.loc[errors["frozen_id"] == "FROZEN-20260619-001"]
        .groupby("error_type", as_index=False)
        .agg(n=("patient_id", "size"), fat_mean=("fat_percent", "mean"), image_probability_sd=("image_probability_sd", "mean"))
    )
    stability = pd.read_csv(robustness_artifact / "stability_by_group.csv")
    stability = stability.loc[stability["repeats"] > 1]
    costs = pd.read_csv(robustness_artifact / "architecture_inference_cost.csv")
    costs = costs.loc[(costs["batch_size"] == 1)].copy()
    feature_costs = pd.read_csv(robustness_artifact / "feature_extraction_cost.csv")

    pswe_sensitivity = pd.read_csv(quantitative_artifacts["pswe_qus_histology_82"] / "metrics_summary.csv")
    pswe_sensitivity = pswe_sensitivity.loc[
        pswe_sensitivity["task"].str.startswith("steatosis")
        & (pswe_sensitivity["feature_set"] == "all_quantitative")
    ]
    rad_sensitivity = pd.read_csv(quantitative_artifacts["rad23_0341_quant_us"] / "metrics_summary.csv")
    rad_sensitivity = rad_sensitivity.loc[rad_sensitivity["model"] == "logistic_l2"]
    nhanes_sensitivity = pd.read_csv(quantitative_artifacts["nhanes_2017_2018_cap_surrogate"] / "metrics_summary.csv")
    nhanes_sensitivity = nhanes_sensitivity.loc[
        (nhanes_sensitivity["feature_set"] == "clinical_core")
        & (nhanes_sensitivity["model"] == "logistic_l2")
    ]
    visual_table = visual.copy()
    visual_table["AUROC (IC95%)"] = visual_table.apply(
        lambda row: f"{fmt(row.auroc)} ({fmt(row.ci_low)}-{fmt(row.ci_high)})", axis=1
    )
    quantitative_table = quantitative.copy()
    quantitative_table["AUROC media (SD)"] = quantitative_table.apply(
        lambda row: f"{fmt(row.auroc)} ({fmt(row.auroc_sd)})", axis=1
    )
    quantitative_table["IC95%"] = quantitative_table.apply(
        lambda row: f"{fmt(row.ci_low)}-{fmt(row.ci_high)}", axis=1
    )
    report = f"""# Resultados maestros para la tesis

Generado desde `experiments/registry.csv`. Las cohortes se mantienen separadas
por modalidad, participante y estandar de referencia.

## Benchmark visual B-mode

{markdown_table(visual_table, ['model', 'AUROC (IC95%)', 'brier', 'ece'], ['Modelo', 'AUROC (IC95%)', 'Brier', 'ECE'])}

El mayor AUROC observado fue el piloto ResNet-18 LUS+TCIA, pero fue escogido
entre alternativas evaluadas sobre la misma cohorte y conserva caracter
exploratorio. La evidencia repetida favorece describir ImageNet y
preentrenamiento por segmentacion como comparables, no como una superioridad
demostrada. Ningun resultado de Byra constituye validacion externa.

## Benchmarks cuantitativos independientes

{markdown_table(quantitative_table, ['dataset', 'reference', 'n', 'task', 'model', 'AUROC media (SD)', 'IC95%', 'brier', 'ece'], ['Fuente', 'Referencia', 'N', 'Tarea', 'Modelo', 'AUROC media (SD)', 'IC95%', 'Brier', 'ECE'])}

pSWE/QUS aporta referencia histologica, RAD23 aporta MRI-PDFF y NHANES aporta
CAP. Estos resultados ensanchan la evaluacion metodologica, pero no deben
promediarse ni presentarse como pacientes adicionales del modelo B-mode.

### Sensibilidad por definicion y variables

**pSWE/QUS, 11 variables**

{markdown_table(pswe_sensitivity, ['task', 'model', 'auroc_mean', 'auroc_sd', 'brier_mean'], ['Corte', 'Modelo', 'AUROC', 'SD', 'Brier'])}

**RAD23, regresion logistica**

{markdown_table(rad_sensitivity, ['feature_set', 'auroc_mean', 'auroc_sd', 'published_auroc'], ['Variables', 'AUROC', 'SD', 'AUROC publicado'])}

**NHANES, conjunto clinico esencial**

{markdown_table(nhanes_sensitivity, ['task', 'auroc_mean', 'auroc_sd', 'brier_mean', 'ece_mean'], ['Corte CAP', 'AUROC', 'SD', 'Brier', 'ECE'])}

## Explicabilidad y artefactos

En el modelo congelado primario, la fraccion media de atribucion dentro del sector fue
{fmt(primary_xai['sector_attention']['mean'])} (IC95% {fmt(primary_xai['sector_attention']['ci_low'])}-{fmt(primary_xai['sector_attention']['ci_high'])}).
El cambio absoluto medio ante perturbaciones sinteticas no anatomicas fue {fmt(primary_xai['artifact_absolute_delta']['mean'])};
al blanquear todo el padding externo fue {fmt(outside)}. El acuerdo medio entre Grad-CAM y oclusion fue
rho={fmt(primary_xai['gradcam_occlusion_spearman']['mean'])}.
Byra no incluye mascaras manuales del higado: estos datos auditan fondo y
bordes, pero no demuestran localizacion hepatica ni causalidad.

{markdown_table(artifact_summary, ['frozen_id', 'perturbation', 'delta_mean', 'delta_median'], ['Modelo', 'Perturbacion', 'Delta medio', 'Delta mediano'])}

El control negativo que usa exclusivamente forma y padding de la mascara obtuvo
AUROC {fmt(geometry['auroc'])} (IC95% {fmt(geometry['auroc_ci_low'])}-{fmt(geometry['auroc_ci_high'])}),
compatible con azar. No se demostro fuga geometrica, aunque la vulnerabilidad OOD al fondo permanece.

### Errores OOF del primario

{markdown_table(error_summary, ['error_type', 'n', 'fat_mean', 'image_probability_sd'], ['Tipo', 'N', 'Grasa media (%)', 'SD media entre imagenes'])}

## Confiabilidad de la referencia

En {reliability['nhanes_iii']['paired_gradable']} pares gradables de NHANES III, el acuerdo entre primera y segunda
lectura fue {fmt(reliability['nhanes_iii']['agreement']['value'])} y kappa de Cohen
{fmt(reliability['nhanes_iii']['cohen_kappa']['value'])}. Steato-score frente a MRS >=5% obtuvo AUROC
{fmt(reliability['steato_score'][0]['auroc'])} en {reliability['steato_score'][0]['n']} participantes.
Esto contextualiza el ruido de referencia y una tecnica cuantitativa publicada; no valida el modelo visual.

## Calibracion, estabilidad y costo

El piloto LUS+TCIA obtuvo Brier {fmt(primary_robustness['brier'])}, ECE {fmt(primary_robustness['ece'])}, intercepto
de calibracion {fmt(primary_robustness['calibration_intercept'])} y pendiente {fmt(primary_robustness['calibration_slope'])}.
El umbral medio fue {fmt(primary_robustness['threshold_mean'])} con SD {fmt(primary_robustness['threshold_sd'])}.
Las curvas de decision son
exploratorias por el tamano muestral y la ausencia de un umbral clinico
prospectivo. Las latencias se refieren a la RTX 4050 Laptop y CPU locales.

{markdown_table(stability, ['stability_group', 'repeats', 'auroc_mean', 'auroc_sd', 'brier_mean', 'ece_mean'], ['Grupo', 'Repeticiones', 'AUROC', 'SD', 'Brier', 'ECE'])}

### Costo de inferencia, batch 1

{markdown_table(costs, ['architecture', 'device', 'parameters', 'parameter_size_mb_fp32', 'latency_image_ms_median'], ['Arquitectura', 'Dispositivo', 'Parametros', 'MB FP32', 'Latencia ms/imagen'])}

### Costo de descriptores clasicos

{markdown_table(feature_costs, ['family', 'features', 'latency_image_ms_median', 'latency_image_ms_p95'], ['Familia', 'Variables', 'Mediana ms/imagen', 'P95 ms/imagen'])}

## Conclusion defendible

La contribucion no es una CNN universal, sino un benchmark auditable que
compara rasgos clasicos, transferencia, preentrenamiento anatomico y medidas
cuantitativas bajo controles de fuga, calibracion e incertidumbre. La tesis
puede sostener resultados internos fuertes y reproducibles; no puede sostener
generalizacion clinica hasta evaluar una cohorte externa congelada (Saudi,
BEHSOF, Montreal, MALLUS o recoleccion local con aprobacion etica).

## Figuras y pies sugeridos

1. `experiments/results/EXP-20260630-002/figures/quantitative_auroc_comparison.png`:
   rendimiento de las combinaciones UGAP, SNR e IBSC frente a MRI-PDFF; las
   barras indican SD entre cinco repeticiones.
2. `experiments/results/EXP-20260630-003/figures/quantitative_auroc_comparison.png`:
   prediccion clinica de CAP >=274 en NHANES; CAP es un sustituto y no un
   diagnostico histologico de MASLD.
3. `experiments/results/EXP-20260630-004/figures/gradcam_occlusion_error_examples.png`:
   ejemplos TP/TN/FP/FN con Grad-CAM y oclusion; los mapas son descriptivos y
   Byra no contiene mascara manual del higado.
4. `experiments/results/EXP-20260630-004/figures/artifact_sensitivity.png`:
   cambio de probabilidad ante perturbaciones; el fondo blanco es un ensayo
   OOD, no una condicion clinica esperada.
5. `experiments/results/EXP-20260630-007/figures/mask_only_auroc.png`:
   control negativo basado solo en geometria; todos los IC95% incluyen 0.5.
6. `experiments/results/EXP-20260630-005/figures/calibration_comparison.png`:
   calibracion OOF; la forma dentada refleja solo 55 pacientes.
7. `experiments/results/EXP-20260630-005/figures/repeated_stability.png`:
   media y SD de tres semillas para ImageNet y preentrenamiento por segmentacion.
8. `experiments/results/EXP-20260630-006/figures/nhanes_iii_reader_agreement.png`:
   concordancia de primera y segunda lectura en 1,067 pares gradables.

## Artefactos principales

- Tabla maestra: `experiments/thesis_master_results.csv`.
- Cuantitativos: {', '.join(quantitative['artifact_dir'])}.
- Explicabilidad: `{str(explainability_artifact.relative_to(ROOT)).replace(chr(92), '/')}`.
- Robustez/costo: `{str(robustness_artifact.relative_to(ROOT)).replace(chr(92), '/')}`.
- Control geometrico: `{str(geometry_artifact.relative_to(ROOT)).replace(chr(92), '/')}`.
- Confiabilidad de referencia: `{str(reliability_artifact.relative_to(ROOT)).replace(chr(92), '/')}`.
- Bitacora completa: `experiments/EXPERIMENT_LOG.md`.
"""
    (ROOT / "experiments/THESIS_MASTER_RESULTS.md").write_text(report, encoding="utf-8")
    (ROOT / "docs/THESIS_RESULTS_DRAFT.md").write_text(
        report.replace("# Resultados maestros para la tesis", "# Borrador tecnico del capitulo de resultados"),
        encoding="utf-8",
    )
    print(f"Wrote {len(master)} master result rows")


if __name__ == "__main__":
    main()
