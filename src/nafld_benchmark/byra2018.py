from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from collections.abc import Callable
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from nafld_benchmark.evaluation import binary_metrics, choose_threshold


@dataclass(frozen=True)
class ByraLoocvResult:
    image_predictions: pd.DataFrame
    patient_predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    tuning: pd.DataFrame
    splits: pd.DataFrame


def make_patient_loocv_splits(metadata: pd.DataFrame) -> pd.DataFrame:
    patients = (
        metadata[["patient_id", "label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    if metadata.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("A patient has inconsistent labels")
    patients["outer_fold"] = np.arange(len(patients), dtype=int)
    return patients[["patient_id", "label", "outer_fold"]]


def _pipeline(params: dict[str, Any], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("variance", VarianceThreshold()),
            ("scale", RobustScaler(quantile_range=(25.0, 75.0))),
            (
                "svm",
                SVC(
                    class_weight="balanced",
                    probability=False,
                    random_state=seed,
                    **params,
                ),
            ),
        ]
    )


def _parameter_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for value in config["c_values"]:
        candidates.append({"kernel": "linear", "C": float(value)})
    for value in config["c_values"]:
        for gamma in config["gamma_values"]:
            candidates.append(
                {"kernel": "rbf", "C": float(value), "gamma": gamma}
            )
    return candidates


def _patient_mean(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    return (
        frame.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), **{value: (value, "mean")})
        .sort_values("patient_id")
        .reset_index(drop=True)
    )


def _inner_predictions(
    features: np.ndarray,
    metadata: pd.DataFrame,
    outer_train: np.ndarray,
    params: dict[str, Any],
    inner_folds: int,
    seed: int,
) -> pd.DataFrame:
    patients = (
        metadata.iloc[outer_train][["patient_id", "label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    splitter = StratifiedKFold(inner_folds, shuffle=True, random_state=seed)
    parts: list[pd.DataFrame] = []
    for inner_fold, (train_rows, validation_rows) in enumerate(
        splitter.split(patients, patients["label"])
    ):
        train_patients = set(patients.iloc[train_rows]["patient_id"])
        validation_patients = set(patients.iloc[validation_rows]["patient_id"])
        train_indices = np.asarray(
            [
                index
                for index in outer_train
                if metadata.iloc[index]["patient_id"] in train_patients
            ]
        )
        validation_indices = np.asarray(
            [
                index
                for index in outer_train
                if metadata.iloc[index]["patient_id"] in validation_patients
            ]
        )
        model = _pipeline(params, seed + inner_fold)
        model.fit(features[train_indices], metadata.iloc[train_indices]["label"])
        part = metadata.iloc[validation_indices][
            ["sample_id", "patient_id", "label"]
        ].copy()
        part["decision"] = model.decision_function(features[validation_indices])
        part["inner_fold"] = inner_fold
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    if len(result) != len(outer_train) or result["sample_id"].duplicated().any():
        raise RuntimeError("Inner OOF predictions are incomplete or duplicated")
    return result


def run_byra_loocv_svm(
    features: np.ndarray,
    metadata: pd.DataFrame,
    svm_config: dict[str, Any],
    inner_folds: int = 5,
    seed: int = 20260619,
    progress: Callable[[int, int], None] | None = None,
) -> ByraLoocvResult:
    if len(features) != len(metadata):
        raise ValueError("Feature and metadata row counts differ")
    candidates = _parameter_grid(svm_config)
    if not candidates:
        raise ValueError("The SVM parameter grid is empty")

    splits = make_patient_loocv_splits(metadata)
    fold_map = splits.set_index("patient_id")["outer_fold"]
    assignments = metadata["patient_id"].map(fold_map).to_numpy()
    image_parts: list[pd.DataFrame] = []
    patient_parts: list[pd.DataFrame] = []
    tuning_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for outer_fold in splits["outer_fold"]:
        outer_train = np.flatnonzero(assignments != outer_fold)
        outer_test = np.flatnonzero(assignments == outer_fold)
        candidate_oof: list[pd.DataFrame] = []
        candidate_scores: list[float] = []
        for candidate_index, params in enumerate(candidates):
            oof = _inner_predictions(
                features,
                metadata,
                outer_train,
                params,
                inner_folds,
                seed + int(outer_fold) * 100,
            )
            patients = _patient_mean(oof, "decision")
            score = float(roc_auc_score(patients["label"], patients["decision"]))
            candidate_oof.append(oof)
            candidate_scores.append(score)
            tuning_rows.append(
                {
                    "outer_fold": int(outer_fold),
                    "candidate_index": candidate_index,
                    "kernel": params["kernel"],
                    "C": params["C"],
                    "gamma": params.get("gamma", ""),
                    "inner_patient_auroc": score,
                    "selected": False,
                }
            )

        best_index = int(np.argmax(candidate_scores))
        tuning_rows[-len(candidates) + best_index]["selected"] = True
        best_params = candidates[best_index]
        best_oof = candidate_oof[best_index]

        calibrator = LogisticRegression(random_state=seed).fit(
            best_oof[["decision"]], best_oof["label"]
        )
        best_oof = best_oof.copy()
        best_oof["probability"] = calibrator.predict_proba(
            best_oof[["decision"]]
        )[:, 1]
        oof_patients = _patient_mean(best_oof, "probability")
        threshold = choose_threshold(
            oof_patients["label"].to_numpy(),
            oof_patients["probability"].to_numpy(),
        )

        final_model = _pipeline(best_params, seed + int(outer_fold))
        final_model.fit(features[outer_train], metadata.iloc[outer_train]["label"])
        test = metadata.iloc[outer_test][
            ["sample_id", "patient_id", "label", "fat_percent"]
        ].copy()
        test["decision"] = final_model.decision_function(features[outer_test])
        test["probability"] = calibrator.predict_proba(test[["decision"]])[:, 1]
        test["outer_fold"] = int(outer_fold)
        test["threshold"] = threshold
        test["prediction"] = (test["probability"] >= threshold).astype(int)
        image_parts.append(test)

        patient = _patient_mean(test, "probability")
        patient["prediction"] = (patient["probability"] >= threshold).astype(int)
        patient["threshold"] = threshold
        patient["outer_fold"] = int(outer_fold)
        patient["kernel"] = best_params["kernel"]
        patient["C"] = best_params["C"]
        patient["gamma"] = best_params.get("gamma", "")
        patient_parts.append(patient)
        fold_rows.append(
            {
                "outer_fold": int(outer_fold),
                "test_patient_id": patient.iloc[0]["patient_id"],
                "test_label": int(patient.iloc[0]["label"]),
                "test_probability": float(patient.iloc[0]["probability"]),
                "inner_patient_auroc": candidate_scores[best_index],
                "threshold": threshold,
                "kernel": best_params["kernel"],
                "C": best_params["C"],
                "gamma": best_params.get("gamma", ""),
            }
        )
        if progress is not None:
            progress(int(outer_fold) + 1, len(splits))

    images = pd.concat(image_parts, ignore_index=True).sort_values("sample_id")
    patients = pd.concat(patient_parts, ignore_index=True).sort_values("patient_id")
    if len(patients) != len(splits) or patients["patient_id"].duplicated().any():
        raise RuntimeError("LOOCV did not produce exactly one row per patient")
    return ByraLoocvResult(
        image_predictions=images.reset_index(drop=True),
        patient_predictions=patients.reset_index(drop=True),
        fold_metrics=pd.DataFrame(fold_rows),
        tuning=pd.DataFrame(tuning_rows),
        splits=splits,
    )


def model_state_sha256(state_dict: Iterable[tuple[str, Any]]) -> str:
    digest = sha256()
    for name, tensor in sorted(state_dict):
        digest.update(name.encode("utf-8"))
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def paired_patient_bootstrap(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    replicates: int = 5000,
    seed: int = 20260619,
) -> dict[str, float]:
    merged = reference[["patient_id", "label", "probability"]].merge(
        candidate[["patient_id", "label", "probability"]],
        on="patient_id",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    if len(merged) != len(reference) or not np.array_equal(
        merged["label_reference"], merged["label_candidate"]
    ):
        raise ValueError("Paired predictions do not cover identical labeled patients")
    point = roc_auc_score(
        merged["label_reference"], merged["probability_candidate"]
    ) - roc_auc_score(merged["label_reference"], merged["probability_reference"])
    rng = np.random.default_rng(seed)
    groups = {
        label: frame.reset_index(drop=True)
        for label, frame in merged.groupby("label_reference")
    }
    differences = []
    for _ in range(replicates):
        sample = pd.concat(
            [
                frame.iloc[rng.integers(0, len(frame), size=len(frame))]
                for frame in groups.values()
            ],
            ignore_index=True,
        )
        differences.append(
            roc_auc_score(sample["label_reference"], sample["probability_candidate"])
            - roc_auc_score(
                sample["label_reference"], sample["probability_reference"]
            )
        )
    return {
        "auroc_difference": float(point),
        "ci_low": float(np.percentile(differences, 2.5)),
        "ci_high": float(np.percentile(differences, 97.5)),
        "probability_candidate_better": float(np.mean(np.asarray(differences) > 0)),
        "n_patients": int(len(merged)),
    }
