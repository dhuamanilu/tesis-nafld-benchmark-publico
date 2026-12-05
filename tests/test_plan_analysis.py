import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from nafld_benchmark.curve_design import make_learning_subsets
from nafld_benchmark.evaluation import expected_calibration_error
from nafld_benchmark.image_quality import describe_image, error_groups, summarize_patients
from nafld_benchmark.paired import align_predictions, differences, draw_weights, stratified_draws, weighted_metrics


def test_weighted_bootstrap_agrees_with_materialized_patient_draws_with_ties():
    labels = np.array([0, 0, 1, 1, 1])
    probabilities = np.array([0, .5, .5, .8, 1.])
    draws = stratified_draws(labels, 32, 731)
    weights = draw_weights(draws)
    scores = weighted_metrics(labels, probabilities, weights)
    for idx, draw in enumerate([np.arange(len(labels)), *draws]):
        y, p = labels[draw], probabilities[draw]
        assert np.bincount(y).tolist() == [2, 3]
        assert scores[idx] == pytest.approx([roc_auc_score(y, p), average_precision_score(y, p),
                                             brier_score_loss(y, p), expected_calibration_error(y, p)])
    pairs = differences({"left": scores, "right": scores})
    assert pairs.value.eq(0).all() and pairs.ci_high.eq(0).all()
    assert pairs.set_index("metric").loc["brier", "favorable_direction"] == "lower"


@pytest.mark.parametrize("issue", ["label", "outer_fold", "probability", "duplicate", "missing"])
def test_prediction_identity_is_strict(issue):
    splits = pd.DataFrame({"patient_id": ["a", "b"], "label": [0, 1], "outer_fold": [0, 0]})
    pred = splits.assign(probability=[.2, .8], prediction=[0, 1])
    assert align_predictions(splits, pred.iloc[::-1]).patient_id.tolist() == ["a", "b"]
    if issue == "duplicate":
        pred.loc[1, "patient_id"] = "a"
    elif issue == "missing":
        pred = pred.iloc[1:]
    else:
        pred.loc[0, issue] = -1 if issue == "probability" else 1
    with pytest.raises(ValueError):
        align_predictions(splits, pred)


def test_quality_uses_eroded_mask_and_aggregates_per_patient():
    mask = np.zeros((15, 15), dtype=bool)
    mask[2:13, 2:13] = True
    image = np.where(mask, 80, 255).astype(np.uint8)
    stats = describe_image(image, mask)
    assert stats["interior_pixels"] == 49
    assert stats["gradient_energy"] == stats["laplacian_energy"] == stats["entropy_bits"] == 0
    assert stats["high_fraction"] == 0 and stats["sector_occupancy"] == pytest.approx(121 / 225)
    frame = pd.DataFrame([dict(sample_id="a1", patient_id="a", **stats),
                          dict(sample_id="a2", patient_id="a", **stats),
                          dict(sample_id="b", patient_id="b", **stats)])
    patients = summarize_patients(frame)
    predictions = pd.DataFrame({"patient_id": ["b", "a"], "label": [1, 0], "prediction": [0, 1]})
    assert error_groups(predictions, patients).error_group.tolist() == ["FN", "FP"]
    assert np.isnan(describe_image(image, np.zeros_like(mask))["gradient_energy"])


def test_learning_subsets_are_paired_nested_and_heldout_free():
    splits = pd.DataFrame([{"patient_id": f"{f}-{n}", "outer_fold": f, "label": int(n >= 4)}
                           for f in range(5) for n in range(11)])
    args = ([.2, .4, .6, .8, 1.], 5, 31)
    design = make_learning_subsets(splits, *args)
    pd.testing.assert_frame_equal(design, make_learning_subsets(splits.iloc[::-1], *args))
    for (outer, _), frame in design.groupby(["outer_fold", "repetition"]):
        heldout = set(splits.loc[splits.outer_fold == outer, "patient_id"])
        previous = set()
        for fraction, group in frame.groupby("fraction"):
            current = set(group.patient_id)
            assert current.isdisjoint(heldout) and previous.issubset(current)
            assert group.label.value_counts().min() >= 3 and len(current) == len(group)
            if fraction == 1:
                assert current | heldout == set(splits.patient_id)
            previous = current
