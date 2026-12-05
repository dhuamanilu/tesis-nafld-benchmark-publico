from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from nafld_benchmark.external import audit_external_cohort, verify_cohort_lock


def _config() -> dict:
    return {
        "cohort_id": "synthetic_external",
        "modality": "B-mode ultrasound",
        "positive_definition": "synthetic binary reference",
        "minimum_patients": 4,
        "minimum_patients_per_class": 2,
        "access": {
            "legal_basis": "synthetic test data",
            "ethics_or_public_basis": "not human data",
            "custodian": "test suite",
        },
        "attestations": {
            "authorization_verified": True,
            "patient_mapping_verified": True,
            "burned_in_phi_reviewed": True,
            "labels_frozen_before_inference": True,
            "inclusion_frozen_before_inference": True,
        },
    }


def _cohort(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    for patient in range(4):
        image = np.full((32, 40), 30 + patient * 40, dtype=np.uint8)
        name = f"image-{patient}.png"
        cv2.imwrite(str(tmp_path / name), image)
        rows.append(
            {
                "sample_id": f"s{patient}",
                "patient_id": f"external-p{patient}",
                "image_path": name,
                "label": int(patient >= 2),
                "site_id": "site-a",
                "device_id": "device-a",
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    development = tmp_path / "development.csv"
    pd.DataFrame({"pixel_sha256": ["not-overlapping"]}).to_csv(
        development, index=False
    )
    return manifest, development


def test_external_cohort_is_hashed_and_lock_verified(tmp_path: Path) -> None:
    manifest, development = _cohort(tmp_path)
    audit = audit_external_cohort(manifest, tmp_path, _config(), development)
    assert audit.n_patients == 4
    assert audit.n_images == 4
    assert audit.class_counts == {0: 2, 1: 2}
    lock = {
        "status": "locked_before_inference",
        "manifest_sha256": audit.manifest_sha256,
        "n_patients": 4,
    }
    verify_cohort_lock(lock, audit)


def test_external_cohort_rejects_unverified_access(tmp_path: Path) -> None:
    manifest, development = _cohort(tmp_path)
    config = _config()
    config["attestations"]["authorization_verified"] = False
    with pytest.raises(ValueError, match="attestations"):
        audit_external_cohort(manifest, tmp_path, config, development)
