from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from nafld_benchmark.data import preprocess_byra_sector
from nafld_benchmark.deep import create_model, prediction_loader, predict_logits
from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.external import (
    audit_external_cohort,
    file_sha256,
    verify_cohort_lock,
)
from nafld_benchmark.plots import save_evaluation_figures
from nafld_benchmark.tracking import environment_snapshot, write_json


ROOT = Path(__file__).resolve().parents[1]


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-lock", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cohort-root", required=True)
    parser.add_argument(
        "--model-lock",
        default="experiments/frozen_models/FROZEN-20260619-001/model_lock.json",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cohort_lock = json.loads(Path(args.cohort_lock).read_text(encoding="utf-8"))
    model_lock = json.loads((ROOT / args.model_lock).read_text(encoding="utf-8"))
    if model_lock.get("status") != "frozen_before_external_inference":
        raise ValueError("Model is not frozen for external inference")
    audit = audit_external_cohort(
        args.manifest,
        args.cohort_root,
        cohort_lock["config"],
        ROOT / "experiments/results/EXP-20260619-018/data_manifest.csv",
    )
    verify_cohort_lock(cohort_lock, audit)

    checkpoint = ROOT / model_lock["checkpoint_path"]
    if file_sha256(checkpoint) != model_lock["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint hash mismatch")
    images = []
    for relative in audit.manifest["image_path"]:
        raw = cv2.imread(str(Path(args.cohort_root) / relative), cv2.IMREAD_GRAYSCALE)
        processed, _ = preprocess_byra_sector(
            raw, model_lock["preprocessing"]["image_size"]
        )
        images.append(processed)
    images = np.stack(images)
    metadata = audit.manifest[["sample_id", "patient_id", "label"]].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(model_lock["architecture"], imagenet=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    logits = predict_logits(
        model,
        prediction_loader(images, metadata, np.arange(len(metadata)), batch_size=32),
        device,
    )
    patients = (
        logits.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"), n_images=("logit", "size"))
        .sort_values("patient_id")
    )
    calibration = model_lock["calibration"]
    patients["probability"] = sigmoid(
        calibration["coefficient"] * patients["logit"].to_numpy()
        + calibration["intercept"]
    )
    patients["prediction"] = (
        patients["probability"] >= calibration["threshold"]
    ).astype(int)
    intervals = stratified_patient_bootstrap(
        patients,
        cohort_lock["config"]["bootstrap_replicates"],
        cohort_lock["config"]["seed"],
    )

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    (output / "figures").mkdir(parents=True)
    audit.manifest.to_csv(output / "audited_manifest.csv", index=False, lineterminator="\n")
    logits.to_csv(output / "predictions_image.csv", index=False, lineterminator="\n")
    patients.to_csv(output / "predictions_patient.csv", index=False, lineterminator="\n")
    write_json(output / "metrics.json", intervals)
    write_json(output / "cohort_lock_snapshot.json", cohort_lock)
    write_json(output / "model_lock_snapshot.json", model_lock)
    write_json(output / "environment.json", environment_snapshot())
    save_evaluation_figures(patients, output / "figures")
    auroc = intervals["auroc"]
    (output / "summary.md").write_text(
        f"""# Validacion externa congelada

- Cohorte: `{cohort_lock['config']['cohort_id']}`
- Modelo: `{model_lock['frozen_model_id']}`
- Pacientes: {audit.n_patients}; imagenes: {audit.n_images}
- AUROC: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Manifest SHA-256: `{audit.manifest_sha256}`
- Model lock SHA-256: `{model_lock['model_lock_sha256']}`

No se realizo ajuste, adaptacion, recalibracion ni cambio de umbral usando la
cohorte externa.
""",
        encoding="utf-8",
    )
    print(f"patient_auroc={auroc['value']:.6f}")
    print(f"output={output}")


if __name__ == "__main__":
    main()
