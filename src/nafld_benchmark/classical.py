from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .evaluation import aggregate_patient_predictions, binary_metrics, choose_threshold


PARAMETER_GRIDS: dict[str, list[dict[str, Any]]] = {
    "svm_rbf": [
        {"C": c, "gamma": gamma}
        for c, gamma in product([0.1, 1.0, 10.0], ["scale", 0.01])
    ],
    "random_forest": [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in product([None, 8], [1, 3])
    ],
    "xgboost": [
        {"max_depth": depth, "learning_rate": rate}
        for depth, rate in product([2, 4], [0.03, 0.1])
    ],
}


def make_estimator(
    family: str, parameters: dict[str, Any], seed: int, *, select_features: bool = False
) -> Pipeline:
    if select_features:
        legacy = make_estimator(family, parameters, seed)
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("select", VarianceThreshold(0.0)),
            *legacy.steps,
        ])
    if family == "svm_rbf":
        model = SVC(kernel="rbf", probability=False, **parameters)
        return Pipeline([("scale", StandardScaler()), ("model", model)])
    if family == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
            **parameters,
        )
        return Pipeline([("model", model)])
    if family == "xgboost":
        model = XGBClassifier(
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
            **parameters,
        )
        return Pipeline([("model", model)])
    raise ValueError(f"Unknown model family: {family}")


def patient_sample_weights(metadata: pd.DataFrame) -> np.ndarray:
    patient_counts = metadata.groupby("patient_id").size()
    patient_labels = metadata.groupby("patient_id")["label"].first()
    class_counts = patient_labels.value_counts()
    class_weights = len(patient_labels) / (2.0 * class_counts)
    return np.asarray(
        [
            class_weights.loc[row.label] / patient_counts.loc[row.patient_id]
            for row in metadata.itertuples()
        ],
        dtype=np.float64,
    )


def _raw_scores(estimator: Pipeline, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(features), dtype=float)
    return np.asarray(estimator.predict_proba(features)[:, 1], dtype=float)


def _fit(estimator: Pipeline, features: np.ndarray, metadata: pd.DataFrame) -> Pipeline:
    estimator.fit(
        features,
        metadata["label"].to_numpy(),
        model__sample_weight=patient_sample_weights(metadata),
    )
    return estimator


def _inner_assignments(metadata: pd.DataFrame, folds: int, seed: int) -> dict[str, int]:
    patients = metadata[["patient_id", "label"]].drop_duplicates().reset_index(drop=True)
    assignments: dict[str, int] = {}
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fold, (_, validation) in enumerate(splitter.split(patients, patients["label"])):
        for patient_id in patients.iloc[validation]["patient_id"]:
            assignments[patient_id] = fold
    return assignments


def _oof_scores(
    features: np.ndarray,
    metadata: pd.DataFrame,
    family: str,
    parameters: dict[str, Any],
    seed: int,
    folds: int,
) -> pd.DataFrame:
    assignments = _inner_assignments(metadata, folds, seed)
    parts = []
    for fold in range(folds):
        validation_mask = metadata["patient_id"].map(assignments).to_numpy() == fold
        estimator = make_estimator(family, parameters, seed + fold)
        _fit(estimator, features[~validation_mask], metadata.loc[~validation_mask])
        part = metadata.loc[validation_mask, ["sample_id", "patient_id", "label"]].copy()
        part["raw_score"] = _raw_scores(estimator, features[validation_mask])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _patient_raw_scores(image_scores: pd.DataFrame) -> pd.DataFrame:
    return (
        image_scores.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), raw_score=("raw_score", "mean"))
        .sort_values("patient_id")
    )


def select_parameters(
    features: np.ndarray,
    metadata: pd.DataFrame,
    family: str,
    seed: int,
    inner_folds: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    results = []
    best_parameters: dict[str, Any] | None = None
    best_score = -np.inf
    for parameters in PARAMETER_GRIDS[family]:
        patient_scores = _patient_raw_scores(
            _oof_scores(features, metadata, family, parameters, seed, inner_folds)
        )
        score = roc_auc_score(patient_scores["label"], patient_scores["raw_score"])
        results.append({"parameters": parameters, "inner_patient_auroc": score})
        if score > best_score:
            best_score = score
            best_parameters = parameters
    if best_parameters is None:
        raise RuntimeError("Parameter selection produced no candidate")
    return best_parameters, pd.DataFrame(results)


def run_nested_patient_cv(
    features: np.ndarray,
    metadata: pd.DataFrame,
    outer_splits: pd.DataFrame,
    family: str,
    seed: int = 20260619,
    inner_folds: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_map = outer_splits.set_index("patient_id")["outer_fold"]
    outer_assignments = metadata["patient_id"].map(fold_map)
    patient_predictions = []
    fold_metrics = []
    tuning_results = []

    for outer_fold in sorted(outer_splits["outer_fold"].unique()):
        test_mask = outer_assignments.to_numpy() == outer_fold
        train_features = features[~test_mask]
        train_metadata = metadata.loc[~test_mask].reset_index(drop=True)
        test_metadata = metadata.loc[test_mask].reset_index(drop=True)

        best_parameters, tuning = select_parameters(
            train_features,
            train_metadata,
            family,
            seed + int(outer_fold) * 100,
            inner_folds,
        )
        tuning["outer_fold"] = outer_fold
        tuning["selected"] = tuning["parameters"].map(lambda value: value == best_parameters)
        tuning_results.append(tuning)

        oof = _patient_raw_scores(
            _oof_scores(
                train_features,
                train_metadata,
                family,
                best_parameters,
                seed + int(outer_fold) * 1000,
                inner_folds,
            )
        )
        calibrator = LogisticRegression(random_state=seed).fit(
            oof[["raw_score"]], oof["label"]
        )
        oof_probability = calibrator.predict_proba(oof[["raw_score"]])[:, 1]
        threshold = choose_threshold(oof["label"].to_numpy(), oof_probability)

        estimator = make_estimator(family, best_parameters, seed + int(outer_fold))
        _fit(estimator, train_features, train_metadata)
        image_test = test_metadata[["sample_id", "patient_id", "label"]].copy()
        image_test["raw_score"] = _raw_scores(estimator, features[test_mask])
        patient_test = _patient_raw_scores(image_test)
        patient_test["probability"] = calibrator.predict_proba(
            patient_test[["raw_score"]]
        )[:, 1]
        patient_test["prediction"] = (patient_test["probability"] >= threshold).astype(int)
        patient_test["threshold"] = threshold
        patient_test["outer_fold"] = outer_fold
        patient_predictions.append(patient_test)

        metrics = binary_metrics(
            patient_test["label"].to_numpy(),
            patient_test["probability"].to_numpy(),
            patient_test["prediction"].to_numpy(),
        )
        fold_metrics.append({"outer_fold": outer_fold, **metrics})

    predictions = pd.concat(patient_predictions, ignore_index=True).sort_values("patient_id")
    if predictions["patient_id"].duplicated().any() or len(predictions) != len(outer_splits):
        raise RuntimeError("Outer predictions are not exactly one row per patient")
    return predictions, pd.DataFrame(fold_metrics), pd.concat(tuning_results, ignore_index=True)
