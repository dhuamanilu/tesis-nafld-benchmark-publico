import numpy as np
import pandas as pd
import pytest

from scripts.run_plan_error_analysis import patient_table, stratum, wilson


def test_strata_follow_histological_grades():
    fat = pd.Series([0, 4, 5, 33, 34, 66, 67, 85])
    assert stratum(fat).tolist() == ["negativo", "negativo", "S1", "S1", "S2", "S2", "S3", "S3"]


def test_wilson_interval_is_bounded_and_not_degenerate_at_one():
    low, high = wilson(8, 8)
    assert 0.6 < low < 1 and high == 1
    assert np.isnan(wilson(0, 0)).all()


def test_patient_table_agreement_and_groups():
    patients = pd.DataFrame({"patient_id": ["a", "b"], "label": [1, 0], "outer_fold": [0, 0],
                             "probability": [0.6, 0.6], "threshold": [0.5, 0.5], "prediction": [1, 1]})
    images = pd.DataFrame({"sample_id": ["a0", "a1", "b0", "b1"], "patient_id": ["a", "a", "b", "b"],
                           "probability": [0.4, 0.8, 0.6, 0.6]})
    fat = pd.DataFrame({"patient_id": ["a", "b"], "fat_percent": [20.0, 2.0]})
    table = patient_table(patients, images, fat).set_index("patient_id")
    assert table.loc["a", "image_agreement"] == 0.5 and table.loc["b", "image_agreement"] == 1
    assert table.loc["a", "error_group"] == "TP" and table.loc["b", "error_group"] == "FP"
    assert table.loc["a", "stratum"] == "S1"
    bad = images.assign(probability=[0.1, 0.1, 0.6, 0.6])
    with pytest.raises(ValueError, match="mean"):
        patient_table(patients, bad, fat)
