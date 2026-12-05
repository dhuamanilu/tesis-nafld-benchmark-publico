from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


LUS_VIEWS = ("FPH", "GBH", "LHA", "LHP", "LHV", "RH", "SPH")


def build_full_lus_manifest(
    zip_path: str | Path,
    seed: int = 20260619,
    validation_fraction: float = 0.2,
) -> pd.DataFrame:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    with ZipFile(zip_path) as archive:
        jpgs = sorted(
            name for name in archive.namelist() if name.lower().endswith(".jpg")
        )
    rows = []
    for path in jpgs:
        parts = path.split("/")
        if len(parts) < 3 or parts[1] not in LUS_VIEWS:
            raise ValueError(f"Unexpected LUS image path: {path}")
        rows.append(
            {
                "source_patient_id": parts[0],
                "patient_id": f"lus-{parts[0]}",
                "view": parts[1],
                "path": path,
            }
        )
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise ValueError("No LUS JPG images found")
    manifest["sample_id"] = [f"lus-i{index:05d}" for index in range(len(manifest))]
    manifest["label"] = manifest["view"].map(
        {view: index for index, view in enumerate(LUS_VIEWS)}
    )

    patients = np.asarray(sorted(manifest["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n_validation = max(1, round(len(patients) * validation_fraction))
    validation = set(patients[:n_validation])
    manifest["split"] = np.where(
        manifest["patient_id"].isin(validation), "validation", "train"
    )
    manifest = manifest[
        [
            "sample_id",
            "patient_id",
            "source_patient_id",
            "view",
            "label",
            "split",
            "path",
        ]
    ].reset_index(drop=True)
    _validate_lus_manifest(manifest)
    return manifest


def _validate_lus_manifest(manifest: pd.DataFrame) -> None:
    if manifest["sample_id"].duplicated().any():
        raise ValueError("LUS sample IDs are not unique")
    split_counts = manifest.groupby("patient_id")["split"].nunique()
    if (split_counts != 1).any():
        raise ValueError("A LUS subject appears in more than one split")
    for split, frame in manifest.groupby("split"):
        if set(frame["view"]) != set(LUS_VIEWS):
            raise ValueError(f"LUS {split} split does not contain every view")


def lus_subject_split_hash(manifest: pd.DataFrame) -> str:
    patients = (
        manifest[["patient_id", "split"]]
        .drop_duplicates()
        .sort_values("patient_id")
    )
    canonical = patients.to_csv(index=False, lineterminator="\n")
    return sha256(canonical.encode("utf-8")).hexdigest()
