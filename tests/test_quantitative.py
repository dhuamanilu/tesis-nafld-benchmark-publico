import numpy as np
import pandas as pd

from nafld_benchmark.quantitative import (
    aggregate_repeated_predictions,
    repeated_nested_predictions,
    summarize_repeats,
)


def test_repeated_nested_cv_is_participant_strict() -> None:
    rng = np.random.default_rng(4)
    labels = np.repeat([0, 1], 15)
    features = pd.DataFrame(
        {
            "signal": labels + rng.normal(0, 0.25, len(labels)),
            "missing": rng.normal(size=len(labels)),
        }
    )
    features.loc[[1, 8, 20], "missing"] = np.nan
    ids = pd.Series([f"p{index:02d}" for index in range(len(labels))])
    predictions, fold_metrics, splits = repeated_nested_predictions(
        features, labels, ids, "logistic_l2", {"C": 1, "max_iter": 500},
        seed=11, outer_folds=3, inner_folds=2, repeats=2,
    )
    assert len(predictions) == len(labels) * 2
    assert predictions.groupby(["repeat", "participant_id"]).size().eq(1).all()
    assert splits.groupby(["repeat", "participant_id"]).size().eq(1).all()
    assert len(fold_metrics) == 6
    aggregate = aggregate_repeated_predictions(predictions)
    assert len(aggregate) == len(labels)
    assert aggregate["repeats"].eq(2).all()
    assert summarize_repeats(predictions)["auroc"].min() > 0.9


def test_duplicate_participants_are_rejected() -> None:
    features = pd.DataFrame({"x": np.arange(8)})
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    ids = np.array(["a", "a", "b", "c", "d", "e", "f", "g"])
    try:
        repeated_nested_predictions(
            features, labels, ids, "logistic_l2", {}, seed=1,
            outer_folds=2, inner_folds=2, repeats=1,
        )
    except ValueError as error:
        assert "one row per participant" in str(error)
    else:
        raise AssertionError("Duplicate participant identifiers were accepted")
