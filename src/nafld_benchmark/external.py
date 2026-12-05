from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "sample_id",
    "patient_id",
    "image_path",
    "label",
    "site_id",
    "device_id",
}
REQUIRED_ATTESTATIONS = {
    "authorization_verified",
    "patient_mapping_verified",
    "burned_in_phi_reviewed",
    "labels_frozen_before_inference",
    "inclusion_frozen_before_inference",
}
PLACEHOLDERS = {"", "tbd", "todo", "pending", "unknown", "replace_me"}


@dataclass(frozen=True)
class ExternalCohortAudit:
    manifest: pd.DataFrame
    manifest_sha256: str
    n_patients: int
    n_images: int
    class_counts: dict[int, int]


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meaningful(value: Any) -> bool:
    return str(value).strip().lower() not in PLACEHOLDERS


def _resolve_inside(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Image path escapes cohort root: {relative}")
    return path


def _decoded_pixel_hash(path: Path) -> tuple[str, int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode external image: {path}")
    return (
        sha256(image.tobytes()).hexdigest(),
        int(image.shape[0]),
        int(image.shape[1]),
    )


def audit_external_cohort(
    manifest_path: str | Path,
    cohort_root: str | Path,
    config: dict[str, Any],
    development_manifest_path: str | Path,
) -> ExternalCohortAudit:
    manifest_path = Path(manifest_path)
    cohort_root = Path(cohort_root)
    manifest = pd.read_csv(manifest_path, dtype={"sample_id": str, "patient_id": str})
    missing = REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"External manifest is missing columns: {sorted(missing)}")
    if manifest.empty:
        raise ValueError("External manifest is empty")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("External sample_id values are not unique")
    if manifest[["sample_id", "patient_id", "image_path"]].isna().any().any():
        raise ValueError("External manifest has missing identifiers or paths")
    labels = pd.to_numeric(manifest["label"], errors="raise").astype(int)
    if not set(labels).issubset({0, 1}):
        raise ValueError("External labels must be binary 0/1")
    manifest["label"] = labels
    if manifest.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("An external patient has inconsistent labels")
    if manifest["patient_id"].str.startswith("byra-p").any():
        raise ValueError("Development patient identifiers appear in external cohort")

    attestations = config.get("attestations", {})
    missing_attestations = [
        key for key in REQUIRED_ATTESTATIONS if attestations.get(key) is not True
    ]
    if missing_attestations:
        raise ValueError(f"Unverified cohort attestations: {sorted(missing_attestations)}")
    for key in ["cohort_id", "modality", "positive_definition"]:
        if not _meaningful(config.get(key)):
            raise ValueError(f"Cohort config field is not frozen: {key}")
    access = config.get("access", {})
    for key in ["legal_basis", "ethics_or_public_basis", "custodian"]:
        if not _meaningful(access.get(key)):
            raise ValueError(f"Cohort access field is not frozen: access.{key}")
    if str(config["modality"]).strip().lower() != "b-mode ultrasound":
        raise ValueError("The frozen model accepts B-mode ultrasound only")

    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    hashes = []
    heights = []
    widths = []
    for relative in manifest["image_path"].astype(str):
        path = _resolve_inside(cohort_root, relative)
        if path.suffix.lower() not in allowed:
            raise ValueError(f"Unsupported external image format: {relative}")
        if not path.is_file():
            raise FileNotFoundError(path)
        pixel_hash, height, width = _decoded_pixel_hash(path)
        hashes.append(pixel_hash)
        heights.append(height)
        widths.append(width)
    manifest["pixel_sha256"] = hashes
    manifest["height"] = heights
    manifest["width"] = widths

    duplicate_patients = manifest.groupby("pixel_sha256")["patient_id"].nunique()
    if (duplicate_patients > 1).any():
        raise ValueError("Exact external images are assigned to different patients")
    development = pd.read_csv(development_manifest_path)
    overlap = set(manifest["pixel_sha256"]) & set(development["pixel_sha256"])
    if overlap:
        raise ValueError(f"External cohort overlaps development pixels: {len(overlap)}")

    patient_table = manifest[["patient_id", "label"]].drop_duplicates()
    class_counts = {
        int(key): int(value)
        for key, value in patient_table["label"].value_counts().sort_index().items()
    }
    minimum_patients = int(config.get("minimum_patients", 1))
    minimum_per_class = int(config.get("minimum_patients_per_class", 1))
    if len(patient_table) < minimum_patients:
        raise ValueError(
            f"External cohort has {len(patient_table)} patients; requires {minimum_patients}"
        )
    if any(class_counts.get(label, 0) < minimum_per_class for label in [0, 1]):
        raise ValueError(
            f"External class counts {class_counts} do not reach {minimum_per_class}"
        )

    canonical = manifest.sort_values(["patient_id", "sample_id"]).to_csv(
        index=False, lineterminator="\n"
    )
    return ExternalCohortAudit(
        manifest=manifest.sort_values(["patient_id", "sample_id"]).reset_index(drop=True),
        manifest_sha256=sha256(canonical.encode("utf-8")).hexdigest(),
        n_patients=int(len(patient_table)),
        n_images=int(len(manifest)),
        class_counts=class_counts,
    )


def verify_cohort_lock(lock: dict[str, Any], audit: ExternalCohortAudit) -> None:
    if lock.get("status") != "locked_before_inference":
        raise ValueError("Cohort is not locked before inference")
    if lock.get("manifest_sha256") != audit.manifest_sha256:
        raise ValueError("External manifest changed after cohort lock")
    if int(lock.get("n_patients", -1)) != audit.n_patients:
        raise ValueError("External patient count changed after cohort lock")
