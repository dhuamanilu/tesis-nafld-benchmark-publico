import numpy as np
import pandas as pd

from nafld_benchmark.classical import run_nested_patient_cv
from nafld_benchmark.splits import make_outer_splits


def test_nested_cv_returns_one_prediction_per_patient() -> None:
    rng = np.random.default_rng(17)
    rows = []
    features = []
    for patient in range(20):
        label = int(patient >= 10)
        for image in range(2):
            rows.append(
                {
                    "sample_id": f"p{patient:02d}-i{image}",
                    "patient_id": f"p{patient:02d}",
                    "label": label,
                    "fat_percent": label * 20,
                }
            )
            features.append(rng.normal(label * 2.0, 0.35, size=5))
    metadata = pd.DataFrame(rows)
    splits = make_outer_splits(metadata, n_splits=2, seed=17)
    predictions, fold_metrics, tuning = run_nested_patient_cv(
        np.asarray(features),
        metadata,
        splits,
        "svm_rbf",
        seed=17,
        inner_folds=2,
    )
    assert len(predictions) == 20
    assert predictions["patient_id"].nunique() == 20
    assert len(fold_metrics) == 2
    assert tuning["selected"].sum() == 2
    assert predictions.groupby("outer_fold")["patient_id"].nunique().sum() == 20
