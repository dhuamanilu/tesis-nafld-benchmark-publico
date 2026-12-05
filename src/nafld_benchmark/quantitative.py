from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import binary_metrics, choose_threshold


@dataclass(frozen=True)
class QuantitativeDataset:
    name: str
    frame: pd.DataFrame
    id_column: str
    feature_sets: dict[str, list[str]]
    tasks: dict[str, pd.Series]
    source_paths: tuple[Path, ...]
    reference: str


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(paths: tuple[Path, ...], root: Path) -> pd.DataFrame:
    rows = []
    for path in paths:
        rows.append(
            {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    return pd.DataFrame(rows)


def _validate_unique(frame: pd.DataFrame, id_column: str, name: str) -> None:
    if frame[id_column].isna().any() or frame[id_column].duplicated().any():
        raise ValueError(f"{name}: participant identifiers must be unique and nonmissing")


def load_pswe_qus(path: str | Path) -> QuantitativeDataset:
    path = Path(path)
    frame = pd.read_excel(path)
    required = {
        "ID", "Steatosis", "Inflammation", "Fibrosis", "pSWE", "munMean",
        "ialphaMean", "kMean", "ikappaMean", "munIQR", "ialphaIQR",
        "kIQR", "ikappaIQR", "TotalACS", "LocalACS",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"pSWE/QUS missing columns: {required - set(frame.columns)}")
    _validate_unique(frame, "ID", "pSWE/QUS")
    qus = [
        "munMean", "ialphaMean", "kMean", "ikappaMean", "munIQR",
        "ialphaIQR", "kIQR", "ikappaIQR", "TotalACS", "LocalACS",
    ]
    tasks = {
        **{f"steatosis_ge_{grade}": (frame["Steatosis"] >= grade).astype(int) for grade in (1, 2, 3)},
        **{f"inflammation_ge_{grade}": (frame["Inflammation"] >= grade).astype(int) for grade in (1, 2, 3)},
        **{f"fibrosis_ge_{grade}": (frame["Fibrosis"] >= grade).astype(int) for grade in (1, 2, 3, 4)},
    }
    return QuantitativeDataset(
        name="pswe_qus_histology_82",
        frame=frame,
        id_column="ID",
        feature_sets={"pswe_only": ["pSWE"], "qus_only": qus, "all_quantitative": ["pSWE", *qus]},
        tasks=tasks,
        source_paths=(path,),
        reference="biopsy_histology",
    )


def load_rad23(path: str | Path) -> QuantitativeDataset:
    path = Path(path)
    frame = pd.read_excel(path)
    required = {"No.", "PDFF", "UGAP", "SNR", "IBSC"}
    if not required.issubset(frame.columns):
        raise ValueError(f"RAD23 missing columns: {required - set(frame.columns)}")
    _validate_unique(frame, "No.", "RAD23")
    return QuantitativeDataset(
        name="rad23_0341_quant_us",
        frame=frame,
        id_column="No.",
        feature_sets={
            "ugap": ["UGAP"],
            "ugap_ibsc": ["UGAP", "IBSC"],
            "ugap_snr": ["UGAP", "SNR"],
            "all_three": ["UGAP", "IBSC", "SNR"],
        },
        tasks={"pdff_ge_5": (frame["PDFF"] >= 5.0).astype(int)},
        source_paths=(path,),
        reference="mri_pdff",
    )


def _read_xpt(directory: Path, stem: str, columns: list[str]) -> pd.DataFrame:
    path = directory / f"{stem}.xpt"
    frame = pd.read_sas(path, format="xport")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{stem} missing columns: {missing}")
    return frame[columns].copy()


def load_nhanes(directory: str | Path, minimum_age: int = 20) -> QuantitativeDataset:
    directory = Path(directory)
    specifications = {
        "LUX_J": ["SEQN", "LUAXSTAT", "LUXCAPM", "LUXSMED"],
        "DEMO_J": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "WTMEC2YR"],
        "BMX_J": ["SEQN", "BMXBMI", "BMXWAIST"],
        "BIOPRO_J": ["SEQN", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSGL"],
        "CBC_J": ["SEQN", "LBXPLTSI"],
        "GHB_J": ["SEQN", "LBXGH"],
        "HDL_J": ["SEQN", "LBDHDD"],
        "TRIGLY_J": ["SEQN", "LBXTR"],
        "DIQ_J": ["SEQN", "DIQ010"],
        "BPQ_J": ["SEQN", "BPQ020"],
        "ALQ_J": ["SEQN", "ALQ130"],
    }
    frame = _read_xpt(directory, "LUX_J", specifications["LUX_J"])
    for stem, columns in list(specifications.items())[1:]:
        frame = frame.merge(_read_xpt(directory, stem, columns), on="SEQN", how="left", validate="one_to_one")
    frame = frame.loc[
        (frame["LUAXSTAT"] == 1)
        & frame["LUXCAPM"].notna()
        & (frame["RIDAGEYR"] >= minimum_age)
    ].copy()
    _validate_unique(frame, "SEQN", "NHANES")

    frame["sex_male"] = (frame["RIAGENDR"] == 1).astype(float)
    for code in (1, 2, 3, 4, 6, 7):
        frame[f"race_{code}"] = (frame["RIDRETH3"] == code).astype(float)
    frame["diabetes_reported"] = (frame["DIQ010"] == 1).astype(float)
    frame["hypertension_reported"] = (frame["BPQ020"] == 1).astype(float)
    frame["alcohol_drinks_day"] = frame["ALQ130"].where(frame["ALQ130"].between(0, 25))

    core = [
        "RIDAGEYR", "sex_male", "race_1", "race_2", "race_3", "race_4",
        "race_6", "race_7", "BMXBMI", "BMXWAIST", "LBXSATSI", "LBXSASSI",
        "LBXSGTSI", "LBXSAL", "LBXSGL", "LBXPLTSI", "LBXGH", "LBDHDD",
    ]
    extended = [*core, "LBXTR", "diabetes_reported", "hypertension_reported", "alcohol_drinks_day"]
    thresholds = (248, 274, 285, 300)
    paths = tuple(directory / f"{stem}.xpt" for stem in specifications)
    return QuantitativeDataset(
        name="nhanes_2017_2018_cap_surrogate",
        frame=frame,
        id_column="SEQN",
        feature_sets={"clinical_core": core, "clinical_extended": extended},
        tasks={f"cap_ge_{threshold}": (frame["LUXCAPM"] >= threshold).astype(int) for threshold in thresholds},
        source_paths=paths,
        reference="cap_surrogate",
    )


def make_estimator(model: str, seed: int, settings: dict[str, Any]) -> Pipeline:
    if model == "logistic_l2":
        classifier = LogisticRegression(
            C=float(settings.get("C", 1.0)),
            max_iter=int(settings.get("max_iter", 3000)),
            class_weight="balanced",
            random_state=seed,
        )
    elif model == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=int(settings.get("n_estimators", 300)),
            max_depth=settings.get("max_depth"),
            min_samples_leaf=int(settings.get("min_samples_leaf", 3)),
            max_features=settings.get("max_features", "sqrt"),
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown quantitative model: {model}")
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", classifier),
        ]
    )


def _safe_folds(labels: np.ndarray, requested: int) -> int:
    smallest_class = int(np.bincount(labels.astype(int), minlength=2).min())
    folds = min(requested, smallest_class)
    if folds < 2:
        raise ValueError("At least two participants per class are required")
    return folds


def repeated_nested_predictions(
    features: pd.DataFrame,
    labels: pd.Series | np.ndarray,
    participant_ids: pd.Series | np.ndarray,
    model: str,
    model_settings: dict[str, Any],
    seed: int,
    outer_folds: int = 5,
    inner_folds: int = 3,
    repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    ids = np.asarray(participant_ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Quantitative input must contain one row per participant")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Binary labels must contain both classes")

    predictions = []
    metrics = []
    splits = []
    n_outer = _safe_folds(y, outer_folds)
    for repeat in range(repeats):
        repeat_seed = seed + repeat * 1000
        outer = StratifiedKFold(n_outer, shuffle=True, random_state=repeat_seed)
        for fold, (train_index, test_index) in enumerate(outer.split(x, y)):
            y_train = y[train_index]
            n_inner = _safe_folds(y_train, inner_folds)
            inner = StratifiedKFold(n_inner, shuffle=True, random_state=repeat_seed + fold)
            estimator = make_estimator(model, repeat_seed + fold, model_settings)
            oof_raw = cross_val_predict(
                clone(estimator), x[train_index], y_train, cv=inner,
                method="predict_proba", n_jobs=None,
            )[:, 1]
            calibrator = LogisticRegression(random_state=repeat_seed + fold).fit(
                oof_raw.reshape(-1, 1), y_train
            )
            oof_probability = calibrator.predict_proba(oof_raw.reshape(-1, 1))[:, 1]
            threshold = choose_threshold(y_train, oof_probability)

            estimator.fit(x[train_index], y_train)
            raw = estimator.predict_proba(x[test_index])[:, 1]
            probability = calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
            decision = (probability >= threshold).astype(int)
            fold_frame = pd.DataFrame(
                {
                    "participant_id": ids[test_index], "label": y[test_index],
                    "probability": probability, "prediction": decision,
                    "threshold": threshold, "repeat": repeat, "outer_fold": fold,
                }
            )
            predictions.append(fold_frame)
            metrics.append(
                {"repeat": repeat, "outer_fold": fold, **binary_metrics(y[test_index], probability, decision)}
            )
            splits.extend(
                {"participant_id": value, "label": int(label), "repeat": repeat, "outer_fold": fold}
                for value, label in zip(ids[test_index], y[test_index])
            )

    prediction_frame = pd.concat(predictions, ignore_index=True)
    expected = len(ids) * repeats
    if len(prediction_frame) != expected or prediction_frame.groupby(["repeat", "participant_id"]).size().max() != 1:
        raise RuntimeError("Repeated CV did not produce exactly one prediction per participant and repeat")
    return prediction_frame, pd.DataFrame(metrics), pd.DataFrame(splits)


def aggregate_repeated_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    result = (
        predictions.groupby("participant_id", as_index=False)
        .agg(
            label=("label", "first"),
            probability=("probability", "mean"),
            prediction_vote=("prediction", "mean"),
            probability_sd=("probability", "std"),
            repeats=("repeat", "nunique"),
        )
    )
    result["prediction"] = (result["prediction_vote"] >= 0.5).astype(int)
    return result


def summarize_repeats(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for repeat, frame in predictions.groupby("repeat"):
        rows.append({"repeat": repeat, **binary_metrics(frame["label"], frame["probability"], frame["prediction"])})
    return pd.DataFrame(rows)
