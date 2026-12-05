import numpy as np
import pandas as pd

from nafld_benchmark.evaluation import (
    aggregate_patient_predictions,
    binary_metrics,
    stratified_patient_bootstrap,
)


def test_patient_aggregation_and_metrics() -> None:
    images = pd.DataFrame(
        {
            "patient_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "probability": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        }
    )
    patients = aggregate_patient_predictions(images)
    assert len(patients) == 4
    metrics = binary_metrics(patients["label"], patients["probability"])
    assert metrics["auroc"] == 1.0
    assert metrics["brier"] < 0.2
    patients["prediction"] = (patients["probability"] >= 0.5).astype(int)
    intervals = stratified_patient_bootstrap(patients, replicates=20, seed=7)
    assert intervals["auroc"]["value"] == 1.0
    assert intervals["auroc"]["ci_low"] == 1.0
