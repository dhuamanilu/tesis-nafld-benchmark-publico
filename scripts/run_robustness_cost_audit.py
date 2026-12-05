from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.calibration import calibration_curve

from nafld_benchmark.evaluation import binary_metrics, stratified_patient_bootstrap
from nafld_benchmark.features import extract_hog, extract_lbp, extract_radiomics
from nafld_benchmark.robustness import (
    benchmark_architecture,
    bootstrap_calibration,
    calibration_slope_intercept,
    decision_curve,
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
    parser.add_argument("--config", default="configs/robustness_cost_audit.yaml")
    parser.add_argument("--experiment-id")
    return parser.parse_args()


def prediction_path(experiment_id: str) -> Path:
    return ROOT / "experiments/results" / experiment_id / "predictions_patient.csv"


def prepare_predictions(specification: dict) -> pd.DataFrame:
    frame = pd.read_csv(prediction_path(specification["id"]))
    required = {"patient_id", "label", "probability", "prediction"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{specification['id']} missing prediction columns: {required - set(frame.columns)}")
    if frame["patient_id"].duplicated().any() or len(frame) != 55:
        raise ValueError(f"{specification['id']} is not one OOF row per Byra patient")
    frame["experiment_id"] = specification["id"]
    frame["model_label"] = specification["label"]
    frame["stability_group"] = specification["group"]
    frame["error_type"] = np.select(
        [
            (frame["label"] == 1) & (frame["prediction"] == 1),
            (frame["label"] == 0) & (frame["prediction"] == 0),
            (frame["label"] == 0) & (frame["prediction"] == 1),
        ],
        ["TP", "TN", "FP"],
        default="FN",
    )
    return frame


def feature_costs(config: dict) -> pd.DataFrame:
    arrays = np.load(ROOT / "experiments/cache/byra_sector_v1/preprocessed.npz")
    images, masks = arrays["images"], arrays["masks"]
    count = min(config["cost"]["feature_images"], len(images))
    rows = []
    functions = {
        "lbp": lambda image, mask: extract_lbp(image, mask),
        "hog": lambda image, mask: extract_hog(image, mask),
        "radiomics": lambda image, mask: extract_radiomics(image, mask, ROOT / "configs/radiomics_byra.yaml"),
    }
    for family, function in functions.items():
        durations = []
        feature_count = None
        for image, mask in zip(images[:count], masks[:count]):
            started = time.perf_counter()
            values, _ = function(image, mask)
            durations.append(time.perf_counter() - started)
            feature_count = len(values)
        rows.append(
            {
                "family": family,
                "images_measured": count,
                "features": feature_count,
                "latency_image_ms_median": np.median(durations) * 1000,
                "latency_image_ms_p95": np.percentile(durations, 95) * 1000,
            }
        )
    return pd.DataFrame(rows)


def save_calibration_figure(predictions: pd.DataFrame, path: Path) -> None:
    chosen = ["LBP+SVM", "ResNet18-ImageNet-1", "ResNet18-LUS-TCIA", "ResNet18-Segmentation-1"]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Perfecta")
    for label in chosen:
        frame = predictions.loc[predictions["model_label"] == label]
        observed, predicted = calibration_curve(frame["label"], frame["probability"], n_bins=6, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=label)
    ax.set(xlabel="Probabilidad OOF predicha", ylabel="Frecuencia observada", title="Calibracion comparada en Byra")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_stability_figure(stability: pd.DataFrame, path: Path) -> None:
    selected = stability.loc[stability["repeats"] > 1]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    positions = np.arange(len(selected))
    ax.bar(positions, selected["auroc_mean"], yerr=selected["auroc_sd"], capsize=5, color=["#33658A", "#F6AE2D"][: len(selected)])
    ax.set_xticks(positions, selected["stability_group"])
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(0.75, 0.95)
    ax.set_ylabel("AUROC media (SD entre semillas)")
    ax.set_title("Estabilidad de validacion anidada repetida")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_decision_figure(curves: pd.DataFrame, path: Path) -> None:
    chosen = ["ResNet18-ImageNet-1", "ResNet18-LUS-TCIA", "ResNet18-Segmentation-1"]
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for label in chosen:
        frame = curves.loc[curves["model_label"] == label]
        ax.plot(frame["threshold"], frame["net_benefit_model"], label=label)
    reference = curves.loc[curves["model_label"] == chosen[0]]
    ax.plot(reference["threshold"], reference["net_benefit_all"], linestyle="--", color="0.5", label="Tratar a todos")
    ax.axhline(0, color="black", linewidth=1, label="Tratar a ninguno")
    ax.set(xlabel="Umbral de decision", ylabel="Beneficio neto", title="Curva de decision exploratoria")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    experiment_id = args.experiment_id or next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    prediction_parts = [prepare_predictions(specification) for specification in config["calibration_experiments"]]
    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions.to_csv(output / "oof_predictions_all_models.csv", index=False, lineterminator="\n")
    calibration_rows = []
    decision_parts = []
    for index, (label, frame) in enumerate(predictions.groupby("model_label", sort=False)):
        metrics = binary_metrics(frame["label"], frame["probability"], frame["prediction"])
        intervals = stratified_patient_bootstrap(
            frame[["patient_id", "label", "probability", "prediction"]],
            config["experiment"]["bootstrap_replicates"],
            config["experiment"]["seed"] + index,
        )
        calibration = bootstrap_calibration(
            frame["label"].to_numpy(), frame["probability"].to_numpy(),
            config["experiment"]["bootstrap_replicates"], config["experiment"]["seed"] + index + 100,
        )
        calibration_rows.append(
            {
                "model_label": label,
                "experiment_id": frame["experiment_id"].iloc[0],
                "stability_group": frame["stability_group"].iloc[0],
                **metrics,
                "auroc_ci_low": intervals["auroc"]["ci_low"],
                "auroc_ci_high": intervals["auroc"]["ci_high"],
                "calibration_intercept": calibration["calibration_intercept"]["value"],
                "calibration_intercept_ci_low": calibration["calibration_intercept"]["ci_low"],
                "calibration_intercept_ci_high": calibration["calibration_intercept"]["ci_high"],
                "calibration_slope": calibration["calibration_slope"]["value"],
                "calibration_slope_ci_low": calibration["calibration_slope"]["ci_low"],
                "calibration_slope_ci_high": calibration["calibration_slope"]["ci_high"],
                "threshold_mean": frame["threshold"].mean() if "threshold" in frame else 0.5,
                "threshold_sd": frame["threshold"].std() if "threshold" in frame else 0.0,
            }
        )
        decision_parts.append(
            decision_curve(frame["label"], frame["probability"], config["decision_curve"]["thresholds"]).assign(model_label=label)
        )
    calibration_frame = pd.DataFrame(calibration_rows)
    curves = pd.concat(decision_parts, ignore_index=True)
    calibration_frame.to_csv(output / "calibration_metrics.csv", index=False, lineterminator="\n")
    curves.to_csv(output / "decision_curves.csv", index=False, lineterminator="\n")

    stability = calibration_frame.groupby("stability_group", as_index=False).agg(
        repeats=("experiment_id", "nunique"),
        auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"),
        brier_mean=("brier", "mean"),
        brier_sd=("brier", "std"),
        ece_mean=("ece", "mean"),
        ece_sd=("ece", "std"),
        threshold_mean=("threshold_mean", "mean"),
        threshold_between_run_sd=("threshold_mean", "std"),
    )
    stability.to_csv(output / "stability_by_group.csv", index=False, lineterminator="\n")
    errors = predictions.pivot(index=["patient_id", "label"], columns="model_label", values="error_type").reset_index()
    errors.to_csv(output / "patient_error_matrix.csv", index=False, lineterminator="\n")

    cost_rows = []
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for architecture in config["cost"]["architectures"]:
        for device in devices:
            for batch_size in config["cost"]["batch_sizes"]:
                cost_rows.append(
                    benchmark_architecture(
                        architecture, device, batch_size,
                        config["cost"]["warmup"], config["cost"]["repeats"],
                    )
                )
    architecture_costs = pd.DataFrame(cost_rows)
    architecture_costs.to_csv(output / "architecture_inference_cost.csv", index=False, lineterminator="\n")
    feature_frame = feature_costs(config)
    feature_frame.to_csv(output / "feature_extraction_cost.csv", index=False, lineterminator="\n")

    historical = []
    for specification in config["calibration_experiments"]:
        environment_path = ROOT / "experiments/results" / specification["id"] / "environment.json"
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        historical.append(
            {
                "experiment_id": specification["id"],
                "model_label": specification["label"],
                "runtime_seconds": environment.get("runtime_seconds"),
                "cuda_device": environment.get("cuda_device"),
            }
        )
    pd.DataFrame(historical).to_csv(output / "historical_training_runtime.csv", index=False, lineterminator="\n")

    save_calibration_figure(predictions, figures / "calibration_comparison.png")
    save_stability_figure(stability, figures / "repeated_stability.png")
    save_decision_figure(curves, figures / "decision_curve_exploratory.png")

    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    primary = calibration_frame.loc[calibration_frame["model_label"] == "ResNet18-LUS-TCIA"].iloc[0]
    metrics = {
        "primary": primary.to_dict(),
        "repeated_groups": stability.loc[stability["repeats"] > 1].to_dict(orient="records"),
        "limitations": [
            "Decision curves are exploratory and not prospective clinical utility",
            "Latency is hardware-specific",
            "Byra contains 55 patients",
        ],
    }
    write_json(output / "metrics.json", metrics)
    summary = f"""# {experiment_id}: robustez, calibracion y costo

- Estado: completed
- Predicciones OOF auditadas: {len(config['calibration_experiments'])} ejecuciones sobre 55 pacientes.
- Piloto LUS+TCIA: AUROC {primary['auroc']:.3f} (IC95% {primary['auroc_ci_low']:.3f}-{primary['auroc_ci_high']:.3f}), Brier {primary['brier']:.3f}, ECE {primary['ece']:.3f}.
- Calibracion del piloto: intercepto {primary['calibration_intercept']:.3f}, pendiente {primary['calibration_slope']:.3f}.
- ImageNet repetido: AUROC {stability.loc[stability['stability_group'] == 'resnet18_imagenet', 'auroc_mean'].iloc[0]:.3f} (SD {stability.loc[stability['stability_group'] == 'resnet18_imagenet', 'auroc_sd'].iloc[0]:.3f}).
- Segmentacion repetida: AUROC {stability.loc[stability['stability_group'] == 'resnet18_segmentation', 'auroc_mean'].iloc[0]:.3f} (SD {stability.loc[stability['stability_group'] == 'resnet18_segmentation', 'auroc_sd'].iloc[0]:.3f}).
- Duracion de auditoria: {environment['runtime_seconds']:.1f} segundos.

La curva de decision es exploratoria y no demuestra beneficio clinico. Los
tiempos corresponden a esta RTX 4050 Laptop y al CPU local. La estabilidad
entre tres semillas es evidencia mas solida que escoger la mejor ejecucion,
pero no sustituye validacion externa.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")

    commit, _ = git_revision()
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "robustness_calibration_cost_audit",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": "uses_existing_oof_predictions",
            "primary_metric": "primary_calibration_slope",
            "primary_value": primary["calibration_slope"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"11 OOF runs; calibration, decision, stability, cost; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - robustez, calibracion y costo

- Estado: `completed`; 11 ejecuciones OOF auditadas.
- Piloto LUS+TCIA: AUROC {primary['auroc']:.3f}, Brier {primary['brier']:.3f}, ECE {primary['ece']:.3f}, pendiente {primary['calibration_slope']:.3f}.
- Artefactos: `{str(output.relative_to(ROOT)).replace(chr(92), '/')}/`.
- Decision: conservar como auditoria transversal; curva de decision solo exploratoria y costos especificos del hardware.
""",
    )
    print(json.dumps({"experiment_id": experiment_id, "primary": metrics["primary"]}, indent=2))


if __name__ == "__main__":
    main()
