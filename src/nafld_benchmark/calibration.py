from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .evaluation import choose_threshold


IMAGE_MEAN = "calibrate_image_then_mean"
SCORE_MEAN = "mean_score_then_calibrate"


def validate_image_scores(frame: pd.DataFrame) -> None:
    required = {"sample_id", "patient_id", "label", "raw_score"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("Incomplete image scores")
    if frame[list(required)].isna().any().any():
        raise ValueError("Image scores contain missing values")
    if frame["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be binary")
    if not np.isfinite(frame["raw_score"].to_numpy(dtype=float)).all():
        raise ValueError("Scores must be finite")
    if frame.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("Inconsistent patient labels")
    for column in ["outer_fold", "inner_fold"]:
        if column in frame and frame.groupby("patient_id")[column].nunique().max() != 1:
            raise ValueError(f"A patient spans multiple {column} values")


def patient_scores(frame: pd.DataFrame) -> pd.DataFrame:
    validate_image_scores(frame)
    grouped = frame.groupby("patient_id", as_index=False).agg(
        label=("label", "first"), raw_score=("raw_score", "mean"),
        n_images=("sample_id", "size"),
    )
    for column in ["outer_fold", "inner_fold"]:
        if column in frame:
            grouped[column] = grouped.patient_id.map(frame.groupby("patient_id")[column].first())
    return grouped.sort_values("patient_id").reset_index(drop=True)


@dataclass
class PatientCalibrator:
    method: str = "sigmoid"
    aggregation: str = IMAGE_MEAN
    seed: int = 20260619
    model: Any = field(default=None, init=False, repr=False)
    threshold: float = field(default=0.5, init=False)
    diagnostics: dict = field(default_factory=dict, init=False)

    def fit(self, internal: pd.DataFrame) -> "PatientCalibrator":
        validate_image_scores(internal)
        if self.method not in {"sigmoid", "isotonic"}:
            raise ValueError("Unknown calibration method")
        if self.aggregation not in {IMAGE_MEAN, SCORE_MEAN}:
            raise ValueError("Unknown aggregation policy")
        patient = patient_scores(internal)
        if patient["label"].nunique() != 2:
            raise ValueError("Calibration requires both patient classes")
        if self.aggregation == IMAGE_MEAN:
            scores = internal["raw_score"].to_numpy(dtype=float)
            labels = internal["label"].to_numpy(dtype=int)
            counts = internal.groupby("patient_id")["sample_id"].transform("size")
            weights = 1.0 / counts.to_numpy(dtype=float)
        else:
            scores = patient["raw_score"].to_numpy(dtype=float)
            labels = patient["label"].to_numpy(dtype=int)
            weights = np.ones(len(patient))
        self.diagnostics = {
            "calibration": self.method, "aggregation": self.aggregation,
            "n_images": len(internal), "n_patients": len(patient),
            "n_negative_patients": int((patient.label == 0).sum()),
            "n_positive_patients": int((patient.label == 1).sum()),
            "sample_weight_sum": float(weights.sum()),
            "n_distinct_scores": int(np.unique(scores).size),
            "status": "ok", "reason": "",
            "exploratory": self.method == "isotonic",
        }
        if self.method == "isotonic":
            if np.unique(scores).size < 2:
                self.diagnostics.update(status="degenerate", reason="constant_scores")
                return self
            self.model = IsotonicRegression(out_of_bounds="clip").fit(
                scores, labels, sample_weight=weights
            )
            self.diagnostics["n_steps"] = int(np.unique(self.model.y_thresholds_).size)
            self.diagnostics["n_thresholds"] = len(self.model.X_thresholds_)
        else:
            self.model = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed).fit(
                scores.reshape(-1, 1), labels, sample_weight=weights
            )
        fitted = self._probability(scores)
        self.diagnostics["n_distinct_probabilities"] = int(np.unique(fitted).size)
        self.diagnostics["extreme_probability_fraction"] = float(
            np.mean((fitted == 0) | (fitted == 1))
        )
        if self.method == "isotonic" and np.ptp(fitted) <= 1e-12:
            self.diagnostics.update(status="degenerate", reason="constant_probabilities")
            return self
        _, development = self.predict(internal)
        self.threshold = choose_threshold(development.label.to_numpy(), development.probability.to_numpy())
        self.diagnostics["threshold"] = self.threshold
        return self

    def _probability(self, values: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Calibrator is not fitted")
        if self.method == "isotonic":
            return np.asarray(self.model.predict(values), dtype=float)
        return self.model.predict_proba(np.asarray(values).reshape(-1, 1))[:, 1]

    def predict(self, scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        validate_image_scores(scores)
        if self.diagnostics.get("status") != "ok":
            raise RuntimeError("Calibrator is not evaluable")
        images = scores.copy()
        images["probability"] = self._probability(images.raw_score.to_numpy(dtype=float))
        patient = patient_scores(scores)
        if self.aggregation == IMAGE_MEAN:
            means = images.groupby("patient_id")["probability"].mean()
            patient["probability"] = patient.patient_id.map(means)
        else:
            patient["probability"] = self._probability(patient.raw_score.to_numpy(dtype=float))
        if "outer_fold" in images:
            patient["outer_fold"] = patient.patient_id.map(
                images.groupby("patient_id")["outer_fold"].first()
            )
        for frame in [images, patient]:
            frame["calibration"] = self.method
            frame["aggregation"] = self.aggregation
            frame["threshold"] = self.threshold
            frame["prediction"] = (frame.probability >= self.threshold).astype(int)
        return images, patient
