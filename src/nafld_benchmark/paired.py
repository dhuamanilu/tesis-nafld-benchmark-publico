from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


IDENTITY = ["patient_id", "label", "outer_fold"]
METRICS = ("auroc", "auprc", "brier", "ece")


def align_predictions(reference: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    fields = [*IDENTITY, "probability", "prediction"]
    for frame, columns in [(reference, IDENTITY), (predictions, fields)]:
        if not set(columns).issubset(frame) or frame.empty or frame[columns].isna().any().any():
            raise ValueError("Missing prediction or split fields")
        if frame.patient_id.duplicated().any() or not frame.label.isin([0, 1]).all():
            raise ValueError("Duplicate patients or invalid labels")
    left = reference[IDENTITY].sort_values("patient_id").reset_index(drop=True)
    right = predictions.sort_values("patient_id").reset_index(drop=True)
    if not left.equals(right[IDENTITY]):
        raise ValueError("Mismatched patients, labels or folds")
    if set(left.label) != {0, 1} or not right.probability.between(0, 1).all():
        raise ValueError("Both classes and finite probabilities in [0, 1] are required")
    if not right.prediction.isin([0, 1]).all():
        raise ValueError("Invalid binary decisions")
    return right


def stratified_draws(labels: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    if replicates < 1 or set(labels) != {0, 1}:
        raise ValueError("Bootstrap requires positive replicates and both classes")
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        population = np.flatnonzero(labels == label)
        parts.append(rng.choice(population, (replicates, len(population)), replace=True))
    return np.concatenate(parts, axis=1)


def draw_weights(draws: np.ndarray) -> np.ndarray:
    n = draws.shape[1]
    counts = np.zeros((len(draws) + 1, n), dtype=np.int32)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, len(counts))[:, None], draws), 1)
    return counts


def weighted_metrics(labels: np.ndarray, probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(-probabilities, kind="stable")
    p, y, w = probabilities[order], labels[order], weights[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(p) != 0) + 1]
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)
    cum_pos, cum_neg = pos.cumsum(axis=1), neg.cumsum(axis=1)
    npos, nneg = cum_pos[:, -1], cum_neg[:, -1]
    tn_lower = nneg[:, None] - cum_neg
    auc = (pos * (tn_lower + 0.5 * neg)).sum(axis=1) / (npos * nneg)
    total = cum_pos + cum_neg
    precision = np.divide(cum_pos, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    ap = (precision * pos).sum(axis=1) / npos
    n = w.sum(axis=1)
    brier = (w * (p - y) ** 2).sum(axis=1) / n
    bins = np.digitize(p, np.linspace(0, 1, 11)[1:-1])
    ece = sum(np.abs((w[:, bins == b] * (p - y)[bins == b]).sum(axis=1)) for b in range(10)) / n
    return np.column_stack([auc, ap, brier, ece])


def metric_intervals(samples: np.ndarray) -> dict:
    low, high = np.percentile(samples[1:], [2.5, 97.5], axis=0)
    return {key: {"value": float(value), "ci_low": float(lo), "ci_high": float(hi)}
            for key, value, lo, hi in zip(METRICS, samples[0], low, high)}


def differences(samples: dict[str, np.ndarray], metrics=METRICS[:3]) -> pd.DataFrame:
    rows = []
    for reference, candidate in combinations(samples, 2):
        intervals = metric_intervals(samples[candidate] - samples[reference])
        for name in metrics:
            rows.append({"reference": reference, "candidate": candidate, "metric": name,
                         "favorable_direction": "lower" if name in {"brier", "ece"} else "higher",
                         **intervals[name]})
    return pd.DataFrame(rows)
