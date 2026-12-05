import numpy as np
import pandas as pd

from nafld_benchmark.byra2018 import (
    make_patient_loocv_splits,
    paired_patient_bootstrap,
    run_byra_loocv_svm,
)


def _synthetic_data() -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(31)
    rows = []
    features = []
    for patient in range(10):
        label = int(patient >= 5)
        for image in range(2):
            rows.append(
                {
                    "sample_id": f"p{patient:02d}-i{image}",
                    "patient_id": f"p{patient:02d}",
                    "label": label,
                    "fat_percent": 20.0 * label,
                }
            )
            features.append(rng.normal(label, 0.4, size=8))
    return np.asarray(features), pd.DataFrame(rows)


def test_byra_loocv_returns_one_prediction_per_patient() -> None:
    features, metadata = _synthetic_data()
    result = run_byra_loocv_svm(
        features,
        metadata,
        {"c_values": [0.1], "gamma_values": ["scale"]},
        inner_folds=2,
        seed=31,
    )
    assert len(result.image_predictions) == 20
    assert len(result.patient_predictions) == 10
    assert result.patient_predictions["patient_id"].nunique() == 10
    assert len(result.splits) == 10
    assert result.tuning.groupby("outer_fold")["selected"].sum().eq(1).all()


def test_loocv_splits_and_paired_bootstrap_are_patient_aligned() -> None:
    _, metadata = _synthetic_data()
    splits = make_patient_loocv_splits(metadata)
    assert splits["outer_fold"].nunique() == 10
    reference = splits[["patient_id", "label"]].copy()
    reference["probability"] = np.linspace(0.2, 0.8, len(reference))
    candidate = reference.copy()
    candidate["probability"] = np.where(candidate["label"], 0.9, 0.1)
    comparison = paired_patient_bootstrap(reference, candidate, replicates=20, seed=3)
    assert comparison["n_patients"] == 10
    assert comparison["auroc_difference"] >= 0
