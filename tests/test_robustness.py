import numpy as np

from nafld_benchmark.robustness import calibration_slope_intercept, decision_curve


def test_calibration_slope_is_finite() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95])
    result = calibration_slope_intercept(labels, probabilities)
    assert np.isfinite(result["calibration_slope"])
    assert result["calibration_slope"] > 0


def test_decision_curve_matches_treat_none_at_no_predictions() -> None:
    labels = np.array([0, 0, 1, 1])
    result = decision_curve(labels, np.array([0.1, 0.2, 0.3, 0.4]), [0.9])
    assert result.iloc[0]["net_benefit_model"] == 0
    assert result.iloc[0]["net_benefit_none"] == 0
