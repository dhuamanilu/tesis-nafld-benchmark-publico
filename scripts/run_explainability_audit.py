from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from nafld_benchmark.deep import create_model
from nafld_benchmark.explainability import (
    GradCam,
    artifact_variants,
    attention_metrics,
    image_tensor,
    map_agreement,
    occlusion_map,
    predict_probabilities,
)
from nafld_benchmark.external import file_sha256
from nafld_benchmark.tracking import (
    append_markdown_log,
    append_registry,
    environment_snapshot,
    git_revision,
    next_experiment_id,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]


class PlattWrappedModel(nn.Module):
    def __init__(self, base: nn.Module, coefficient: float, intercept: float) -> None:
        super().__init__()
        self.base = base
        self.coefficient = coefficient
        self.intercept = intercept

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.base(tensor) * self.coefficient + self.intercept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/explainability_audit.yaml")
    parser.add_argument("--experiment-id")
    return parser.parse_args()


def load_locked_model(specification: dict, device: torch.device) -> tuple[nn.Module, dict]:
    lock_path = ROOT / "experiments/frozen_models" / specification["frozen_id"] / "model_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    checkpoint = ROOT / lock["checkpoint_path"]
    if file_sha256(checkpoint) != lock["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    base = create_model(lock["architecture"], imagenet=False)
    base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    calibration = lock["calibration"]
    model = PlattWrappedModel(base, calibration["coefficient"], calibration["intercept"])
    return model.to(device).eval(), lock


def bootstrap_mean(values: np.ndarray, seed: int, replicates: int) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    samples = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(replicates)])
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
    }


def representative_indices(table: pd.DataFrame) -> dict[str, int]:
    result = {}
    for patient_id, group in table.groupby("patient_id"):
        center = group["frozen_probability"].mean()
        result[patient_id] = int((group["frozen_probability"] - center).abs().idxmin())
    return result


def error_label(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [
                (frame["label"] == 1) & (frame["prediction"] == 1),
                (frame["label"] == 0) & (frame["prediction"] == 0),
                (frame["label"] == 0) & (frame["prediction"] == 1),
            ],
            ["TP", "TN", "FP"],
            default="FN",
        ),
        index=frame.index,
    )


def save_attention_figure(patient: pd.DataFrame, path: Path) -> None:
    columns = ["sector_attention_fraction", "sector_border_fraction", "central_fraction"]
    labels = ["Dentro del sector", "Borde / sector", "Centro / sector"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for axis, column, label in zip(axes, columns, labels):
        groups = [group[column].dropna().to_numpy() for _, group in patient.groupby("frozen_id")]
        names = [name for name, _ in patient.groupby("frozen_id")]
        axis.boxplot(groups, tick_labels=names, showfliers=False)
        axis.set_title(label)
        axis.tick_params(axis="x", rotation=25)
        axis.set_ylim(0, 1)
    fig.suptitle("Distribucion de atencion Grad-CAM por paciente")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_artifact_figure(artifacts: pd.DataFrame, path: Path) -> None:
    order = ["outside_white", "top_band_white", "right_band_white", "corner_marker", "central_occlusion"]
    models = list(artifacts["frozen_id"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(13, 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, model_id in zip(axes, models):
        selected = artifacts.loc[artifacts["frozen_id"] == model_id]
        groups = [selected.loc[selected["perturbation"] == name, "absolute_probability_delta"].to_numpy() for name in order]
        axis.boxplot(groups, tick_labels=order, showfliers=False)
        axis.set_title(model_id)
        axis.tick_params(axis="x", rotation=35)
        axis.set_ylabel("Cambio absoluto de probabilidad")
    fig.suptitle("Sensibilidad a artefactos y oclusion anatomica")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def overlay(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    color = cv2.applyColorMap(np.uint8(np.clip(heatmap, 0, 1) * 255), cv2.COLORMAP_JET)
    gray = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(cv2.addWeighted(gray, 0.55, color, 0.45, 0), cv2.COLOR_BGR2RGB)


def select_error_examples(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for frozen_id, model_frame in errors.groupby("frozen_id"):
        for kind in ["TP", "TN", "FP", "FN"]:
            candidates = model_frame.loc[model_frame["error_type"] == kind]
            if candidates.empty:
                continue
            if kind in {"TP", "FP"}:
                row = candidates.sort_values("probability", ascending=False).iloc[0]
            else:
                row = candidates.sort_values("probability").iloc[0]
            rows.append(row)
    return pd.DataFrame(rows)


def save_contact_sheet(
    examples: pd.DataFrame,
    representatives: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]],
    path: Path,
) -> None:
    if examples.empty:
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)))
    axes = np.atleast_2d(axes)
    for row_index, row in enumerate(examples.itertuples()):
        image, gradcam, occlusion = representatives[(row.frozen_id, row.patient_id)]
        axes[row_index, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[row_index, 1].imshow(overlay(image, gradcam))
        axes[row_index, 2].imshow(overlay(image, occlusion))
        axes[row_index, 0].set_ylabel(f"{row.frozen_id}\n{row.error_type} p={row.probability:.2f}")
        for column, title in enumerate(["Entrada", "Grad-CAM", "Oclusion"]):
            axes[row_index, column].set_title(title)
            axes[row_index, column].set_xticks([])
            axes[row_index, column].set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment_id = args.experiment_id or next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    arrays = np.load(ROOT / config["data"]["cache_path"])
    images = arrays["images"]
    masks = arrays["masks"]
    manifest = pd.read_csv(ROOT / config["data"]["manifest_path"])
    if len(images) != len(masks) or len(images) != len(manifest):
        raise ValueError("Byra cache arrays and manifest do not align")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_tables = []
    artifact_tables = []
    occlusion_tables = []
    error_tables = []
    representative_maps: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    model_locks = []

    for model_index, specification in enumerate(config["models"]):
        frozen_id = specification["frozen_id"]
        model, lock = load_locked_model(specification, device)
        model_locks.append(lock)
        baseline = predict_probabilities(model, images, device)
        table = manifest[["sample_id", "patient_id", "image_index", "label", "fat_percent"]].copy()
        table["frozen_probability"] = baseline
        table["frozen_id"] = frozen_id
        representatives = representative_indices(table)

        gradcam = GradCam(model, model.base.layer4)
        gradcam_maps: dict[int, np.ndarray] = {}
        attention_rows = []
        for index, (image, mask) in enumerate(zip(images, masks)):
            result = gradcam(image_tensor(image, device))
            attention_rows.append({"image_row": index, **attention_metrics(result.heatmap, mask)})
            if index in set(representatives.values()):
                gradcam_maps[index] = result.heatmap.astype(np.float32)
        gradcam.close()
        table = table.join(pd.DataFrame(attention_rows).set_index("image_row"), how="left")
        image_tables.append(table)

        for perturbation in ["outside_white", "top_band_white", "right_band_white", "corner_marker", "central_occlusion"]:
            variants = np.stack([
                artifact_variants(image, mask, config["analysis"]["artifact_band_fraction"])[perturbation]
                for image, mask in zip(images, masks)
            ])
            probability = predict_probabilities(model, variants, device)
            artifact_tables.append(
                table[["sample_id", "patient_id", "label", "frozen_id"]].assign(
                    perturbation=perturbation,
                    baseline_probability=baseline,
                    perturbed_probability=probability,
                    probability_delta=probability - baseline,
                    absolute_probability_delta=np.abs(probability - baseline),
                )
            )
            del variants

        for patient_id, index in representatives.items():
            occlusion, _ = occlusion_map(
                model, images[index], masks[index], device, config["analysis"]["occlusion_grid"]
            )
            gradcam_map = gradcam_maps[index]
            agreement = map_agreement(gradcam_map, occlusion, masks[index])
            occlusion_tables.append(
                pd.DataFrame(
                    [{
                        "frozen_id": frozen_id,
                        "patient_id": patient_id,
                        "sample_id": manifest.iloc[index]["sample_id"],
                        "gradcam_occlusion_spearman": agreement,
                    }]
                )
            )
            representative_maps[(frozen_id, patient_id)] = (images[index], gradcam_map, occlusion)

        patient_attention = table.groupby("patient_id", as_index=False).agg(
            image_probability_mean=("frozen_probability", "mean"),
            image_probability_sd=("frozen_probability", "std"),
            sector_attention_fraction=("sector_attention_fraction", "mean"),
            sector_border_fraction=("sector_border_fraction", "mean"),
            central_fraction=("central_fraction", "mean"),
            attention_entropy=("attention_entropy", "mean"),
        )
        oof = pd.read_csv(ROOT / "experiments/results" / specification["source_experiment"] / "predictions_patient.csv")
        oof["error_type"] = error_label(oof)
        oof["decision_margin"] = (oof["probability"] - oof["threshold"]).abs()
        oof = oof.merge(manifest[["patient_id", "fat_percent"]].drop_duplicates(), on="patient_id", how="left", validate="one_to_one")
        oof = oof.merge(patient_attention, on="patient_id", how="left", validate="one_to_one")
        oof["frozen_id"] = frozen_id
        oof["source_experiment"] = specification["source_experiment"]
        error_tables.append(oof)
        del model
        torch.cuda.empty_cache()

    image_frame = pd.concat(image_tables, ignore_index=True)
    artifact_frame = pd.concat(artifact_tables, ignore_index=True)
    occlusion_frame = pd.concat(occlusion_tables, ignore_index=True)
    errors = pd.concat(error_tables, ignore_index=True)
    patient_frame = image_frame.groupby(["frozen_id", "patient_id"], as_index=False).agg(
        label=("label", "first"),
        fat_percent=("fat_percent", "first"),
        image_probability_mean=("frozen_probability", "mean"),
        image_probability_sd=("frozen_probability", "std"),
        sector_attention_fraction=("sector_attention_fraction", "mean"),
        sector_border_fraction=("sector_border_fraction", "mean"),
        central_fraction=("central_fraction", "mean"),
        top_band_fraction=("top_band_fraction", "mean"),
        bottom_band_fraction=("bottom_band_fraction", "mean"),
        attention_entropy=("attention_entropy", "mean"),
    )
    artifact_patient = artifact_frame.groupby(["frozen_id", "patient_id", "perturbation"], as_index=False).agg(
        absolute_probability_delta=("absolute_probability_delta", "mean"),
        signed_probability_delta=("probability_delta", "mean"),
    )

    image_frame.to_csv(output / "explainability_by_image.csv", index=False, lineterminator="\n")
    patient_frame.to_csv(output / "explainability_by_patient.csv", index=False, lineterminator="\n")
    artifact_frame.to_csv(output / "artifact_sensitivity_by_image.csv", index=False, lineterminator="\n")
    artifact_patient.to_csv(output / "artifact_sensitivity_by_patient.csv", index=False, lineterminator="\n")
    occlusion_frame.to_csv(output / "gradcam_occlusion_agreement.csv", index=False, lineterminator="\n")
    errors.to_csv(output / "oof_error_analysis.csv", index=False, lineterminator="\n")
    write_json(output / "model_locks.json", model_locks)

    save_attention_figure(patient_frame, figures / "attention_distribution.png")
    save_artifact_figure(artifact_frame, figures / "artifact_sensitivity.png")
    examples = select_error_examples(errors)
    examples.to_csv(output / "selected_error_examples.csv", index=False, lineterminator="\n")
    save_contact_sheet(examples, representative_maps, figures / "gradcam_occlusion_error_examples.png")

    metrics = {"models": {}, "limitations": ["Byra has sector masks, not manual liver masks", "Attribution is descriptive and not causal"]}
    replicates = config["analysis"]["bootstrap_replicates"]
    for model_index, frozen_id in enumerate(patient_frame["frozen_id"].unique()):
        selected = patient_frame.loc[patient_frame["frozen_id"] == frozen_id]
        artifact_selected = artifact_patient.loc[
            (artifact_patient["frozen_id"] == frozen_id)
            & (artifact_patient["perturbation"] != "central_occlusion")
        ]
        agreement = occlusion_frame.loc[occlusion_frame["frozen_id"] == frozen_id, "gradcam_occlusion_spearman"]
        metrics["models"][frozen_id] = {
            "sector_attention": bootstrap_mean(selected["sector_attention_fraction"].to_numpy(), config["experiment"]["seed"] + model_index, replicates),
            "border_attention": bootstrap_mean(selected["sector_border_fraction"].to_numpy(), config["experiment"]["seed"] + model_index + 10, replicates),
            "artifact_absolute_delta": bootstrap_mean(artifact_selected["absolute_probability_delta"].to_numpy(), config["experiment"]["seed"] + model_index + 20, replicates),
            "gradcam_occlusion_spearman": bootstrap_mean(agreement.to_numpy(), config["experiment"]["seed"] + model_index + 30, replicates),
            "oof_errors": errors.loc[errors["frozen_id"] == frozen_id, "error_type"].value_counts().to_dict(),
        }
    write_json(output / "metrics.json", metrics)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)

    primary_id = config["models"][0]["frozen_id"]
    primary = metrics["models"][primary_id]
    summary = f"""# {experiment_id}: explicabilidad y auditoria de artefactos

- Estado: completed
- Modelos: {', '.join(metrics['models'])}
- Imagenes/pacientes: {len(images)}/{manifest['patient_id'].nunique()}
- Atencion del primario dentro del sector: {primary['sector_attention']['mean']:.3f} (IC95% {primary['sector_attention']['ci_low']:.3f}-{primary['sector_attention']['ci_high']:.3f})
- Cambio absoluto medio ante artefactos sinteticos: {primary['artifact_absolute_delta']['mean']:.3f} (IC95% {primary['artifact_absolute_delta']['ci_low']:.3f}-{primary['artifact_absolute_delta']['ci_high']:.3f})
- Acuerdo Grad-CAM/oclusion: rho {primary['gradcam_occlusion_spearman']['mean']:.3f} (IC95% {primary['gradcam_occlusion_spearman']['ci_low']:.3f}-{primary['gradcam_occlusion_spearman']['ci_high']:.3f})
- Duracion: {environment['runtime_seconds']:.1f} segundos

Los mapas permiten auditar fondo, borde y sensibilidad a artefactos. No prueban
que la red localice el higado porque Byra no incluye mascaras manuales del
organo. Los errores proceden de predicciones OOF; los mapas proceden de los
modelos finales congelados y se interpretan solo de forma descriptiva.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")

    commit, _ = git_revision()
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "explainability_artifact_audit",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": "oof_source_splits_unchanged",
            "primary_metric": "sector_attention_fraction",
            "primary_value": primary["sector_attention"]["mean"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Grad-CAM, occlusion, artifact stress tests; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - explicabilidad y auditoria de artefactos

- Estado: `completed`.
- Modelos: `{', '.join(metrics['models'])}`; 550 imagenes/55 pacientes.
- Primario dentro del sector: {primary['sector_attention']['mean']:.3f} (IC95% {primary['sector_attention']['ci_low']:.3f}-{primary['sector_attention']['ci_high']:.3f}).
- Cambio ante artefactos: {primary['artifact_absolute_delta']['mean']:.3f}; acuerdo Grad-CAM/oclusion rho={primary['gradcam_occlusion_spearman']['mean']:.3f}.
- Artefactos: `{str(output.relative_to(ROOT)).replace(chr(92), '/')}/`.
- Decision: conservar como auditoria descriptiva; no afirmar localizacion hepatica sin mascaras de organo.
""",
    )
    print(json.dumps({"experiment_id": experiment_id, "primary": primary}, indent=2))


if __name__ == "__main__":
    main()
