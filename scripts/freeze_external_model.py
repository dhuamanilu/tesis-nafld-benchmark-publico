from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression

from nafld_benchmark.data import load_byra, sample_manifest
from nafld_benchmark.deep import train_model
from nafld_benchmark.evaluation import choose_threshold
from nafld_benchmark.tracking import environment_snapshot, git_revision, write_json
from nafld_benchmark.external import file_sha256


ROOT = Path(__file__).resolve().parents[1]
SOURCE_EXPERIMENT = "EXP-20260619-018"
FROZEN_ID = "FROZEN-20260619-001"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-experiment", default=SOURCE_EXPERIMENT)
    parser.add_argument("--frozen-id", default=FROZEN_ID)
    parser.add_argument(
        "--role", choices=["primary", "secondary_comparator"], default="primary"
    )
    parser.add_argument("--selection-rule")
    return parser.parse_args()


def canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def main() -> None:
    args = parse_args()
    source_experiment = args.source_experiment
    frozen_id = args.frozen_id
    source = ROOT / "experiments" / "results" / source_experiment
    output = ROOT / "experiments" / "frozen_models" / frozen_id
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    cache = ROOT / "experiments" / "cache" / "frozen_external"
    cache.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    images = np.load(ROOT / "experiments/cache/byra_sector_v1/preprocessed.npz")["images"]
    manifest = sample_manifest(load_byra(ROOT / config["data"]["mat_path"]))
    metadata = manifest[["sample_id", "patient_id", "label", "fat_percent"]].copy()
    oof = pd.read_csv(source / "predictions_patient.csv")
    fixed_epochs = int(np.median(oof["selected_epochs"]))

    calibrator = LogisticRegression(random_state=config["experiment"]["seed"]).fit(
        oof[["logit"]], oof["label"]
    )
    oof = oof.copy()
    oof["frozen_probability"] = calibrator.predict_proba(oof[["logit"]])[:, 1]
    threshold = choose_threshold(oof["label"].to_numpy(), oof["frozen_probability"].to_numpy())
    oof["frozen_prediction"] = (oof["frozen_probability"] >= threshold).astype(int)

    encoder_path = config["run"].get("encoder_checkpoint")
    encoder = ROOT / encoder_path if encoder_path else None
    result = train_model(
        "resnet18",
        images,
        metadata,
        np.arange(len(metadata)),
        None,
        config["deep_models"]["batch_size"],
        config["deep_models"]["max_epochs_head"],
        config["deep_models"]["max_epochs_finetune"],
        config["deep_models"]["early_stopping_patience"],
        config["experiment"]["seed"],
        fixed_epochs=fixed_epochs,
        encoder_checkpoint=encoder,
    )
    checkpoint = cache / f"resnet18_{frozen_id.lower().replace('-', '_')}_byra_final.pt"
    torch.save(result.model.state_dict(), checkpoint)
    del result.model
    torch.cuda.empty_cache()

    commit, status = git_revision()
    metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    default_rule = (
        "highest development patient AUROC among preregistered benchmark models"
        if args.role == "primary"
        else "predefined secondary full-corpus anatomical comparator after repeated split sensitivity; does not replace primary"
    )
    lock = {
        "frozen_model_id": frozen_id,
        "role": args.role,
        "status": "frozen_before_external_inference",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_experiment": source_experiment,
        "selection_rule": args.selection_rule or default_rule,
        "architecture": "resnet18",
        "initialization": config["run"]["initialization"],
        "checkpoint_path": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": file_sha256(checkpoint),
        "encoder_checkpoint_sha256": file_sha256(encoder) if encoder else None,
        "preprocessing": {
            "name": "byra_sector_v1",
            "image_size": 224,
            "normalization": "ImageNet mean/std after grayscale replication",
        },
        "training": {
            "development_patients": 55,
            "development_images": 550,
            "fixed_epochs": fixed_epochs,
            "epoch_selection_rule": "median outer-fold selected epochs",
            "seed": config["experiment"]["seed"],
        },
        "calibration": {
            "method": "logistic_platt_on_development_oof_patient_logits",
            "coefficient": float(calibrator.coef_[0, 0]),
            "intercept": float(calibrator.intercept_[0]),
            "threshold": float(threshold),
        },
        "development_evidence": {
            "patient_auroc": metrics["auroc"]["value"],
            "patient_auroc_ci95": [
                metrics["auroc"]["ci_low"],
                metrics["auroc"]["ci_high"],
            ],
            "split_hash": pd.read_csv(ROOT / "experiments/registry.csv")
            .set_index("experiment_id")
            .loc[source_experiment, "split_hash"],
            "manifest_sha256": file_sha256(source / "data_manifest.csv"),
        },
        "code": {"git_commit": commit, "git_status_at_start": status},
        "forbidden_external_actions": [
            "fine_tuning",
            "batch_norm_adaptation",
            "external_recalibration",
            "threshold_selection",
            "label_aware_exclusion",
        ],
    }
    repeated_summary = ROOT / "experiments/repeated_nested_summary.json"
    if args.role == "secondary_comparator" and repeated_summary.exists():
        repeated = json.loads(repeated_summary.read_text(encoding="utf-8"))
        lock["repeated_sensitivity"] = {
            "artifact": str(repeated_summary.relative_to(ROOT)).replace("\\", "/"),
            "artifact_sha256": file_sha256(repeated_summary),
            "repeats": repeated["repeats"],
            "auroc_mean": repeated["segmentation_auroc"]["mean"],
            "auroc_sample_sd": repeated["segmentation_auroc"]["sample_sd"],
            "delta_vs_imagenet_mean": repeated[
                "auroc_delta_segmentation_minus_imagenet"
            ]["mean"],
            "delta_vs_imagenet_sample_sd": repeated[
                "auroc_delta_segmentation_minus_imagenet"
            ]["sample_sd"],
        }
    lock["model_lock_sha256"] = canonical_hash(lock)
    write_json(output / "model_lock.json", lock)
    oof.to_csv(output / "calibration_oof.csv", index=False, lineterminator="\n")
    result.history.to_csv(output / "final_training_history.csv", index=False, lineterminator="\n")
    environment = environment_snapshot()
    environment["model_checkpoint_sha256"] = lock["checkpoint_sha256"]
    write_json(output / "environment.json", environment)
    (output / "summary.md").write_text(
        f"""# {frozen_id}: modelo para validacion externa

- Fuente de seleccion: `{source_experiment}`
- Rol: {args.role}
- Arquitectura: ResNet-18 con inicializacion {config['run']['initialization']}
- Entrenamiento final: 55 pacientes, 550 imagenes, {fixed_epochs} epocas
- Calibracion: Platt sobre logits OOF de desarrollo
- Umbral congelado: {threshold:.6f}
- Checkpoint SHA-256: `{lock['checkpoint_sha256']}`
- Model lock SHA-256: `{lock['model_lock_sha256']}`

No se permite ajuste, AdaBN, recalibracion ni cambio de umbral con la cohorte
externa. Este artefacto no tiene una metrica externa hasta abrir una cohorte
independiente previamente congelada.
""",
        encoding="utf-8",
    )
    print(json.dumps({"frozen_model_id": frozen_id, "model_lock": lock}, indent=2))


if __name__ == "__main__":
    main()
