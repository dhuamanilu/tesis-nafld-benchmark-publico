from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def aggregate_patient_predictions(image_predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"patient_id", "label", "probability"}
    if not required.issubset(image_predictions.columns):
        raise ValueError(f"Missing prediction columns: {required - set(image_predictions)}")
    if image_predictions.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("A patient has inconsistent labels")
    aggregations: dict[str, tuple[str, str]] = {
        "label": ("label", "first"),
        "probability": ("probability", "mean"),
        "n_images": ("probability", "size"),
    }
    if "outer_fold" in image_predictions:
        aggregations["outer_fold"] = ("outer_fold", "first")
    return (
        image_predictions.groupby("patient_id", as_index=False)
        .agg(**aggregations)
        .sort_values("patient_id")
        .reset_index(drop=True)
    )


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    result = 0.0
    for index in range(bins):
        selected = indices == index
        if selected.any():
            result += selected.mean() * abs(
                labels[selected].mean() - probabilities[selected].mean()
            )
    return float(result)


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    decisions: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    decisions = (
        np.asarray(decisions, dtype=int)
        if decisions is not None
        else (probabilities >= threshold).astype(int)
    )
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, decisions)),
        "macro_f1": float(f1_score(labels, decisions, average="macro")),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "brier": float(brier_score_loss(labels, probabilities)),
        "ece": expected_calibration_error(labels, probabilities),
    }


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    scores = [
        balanced_accuracy_score(labels, probabilities >= candidate)
        for candidate in candidates
    ]
    best = np.flatnonzero(np.asarray(scores) == np.max(scores))
    return float(candidates[best[len(best) // 2]])


def stratified_patient_bootstrap(
    predictions: pd.DataFrame,
    replicates: int = 2000,
    seed: int = 20260619,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    classes = {
        label: frame.reset_index(drop=True)
        for label, frame in predictions.groupby("label")
    }
    metric_samples: dict[str, list[float]] = {}
    for _ in range(replicates):
        sampled = pd.concat(
            [
                frame.iloc[rng.integers(0, len(frame), size=len(frame))]
                for frame in classes.values()
            ],
            ignore_index=True,
        )
        metrics = binary_metrics(
            sampled["label"].to_numpy(),
            sampled["probability"].to_numpy(),
            sampled["prediction"].to_numpy() if "prediction" in sampled else None,
        )
        for name, value in metrics.items():
            metric_samples.setdefault(name, []).append(value)

    point = binary_metrics(
        predictions["label"].to_numpy(),
        predictions["probability"].to_numpy(),
        predictions["prediction"].to_numpy() if "prediction" in predictions else None,
    )
    return {
        name: {
            "value": point[name],
            "ci_low": float(np.nanpercentile(values, 2.5)),
            "ci_high": float(np.nanpercentile(values, 97.5)),
        }
        for name, values in metric_samples.items()
    }
