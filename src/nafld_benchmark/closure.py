from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .calibration import IMAGE_MEAN, SCORE_MEAN, PatientCalibrator, patient_scores
from .classical import PARAMETER_GRIDS, _fit, _inner_assignments, _raw_scores, make_estimator
from .deep import predict_logits, prediction_loader, train_model
from .evaluation import binary_metrics
from .measurement import ResourceMeasurement
from .splits import validate_outer_splits


DEEP_CANDIDATES = [
    {"head_lr": head, "finetune_lr": head / 10, "weight_decay": decay}
    for head in [0.001, 0.0003] for decay in [0.0001, 0.001]
]


@dataclass
class ClosureResult:
    parts: dict[str, list[pd.DataFrame]] = field(default_factory=dict)

    def add(self, name: str, value: pd.DataFrame | list[dict]):
        value = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
        if not value.empty:
            self.parts.setdefault(name, []).append(value)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {name: pd.concat(parts, ignore_index=True) for name, parts in self.parts.items()}


def validate_inputs(values: np.ndarray, metadata: pd.DataFrame, splits: pd.DataFrame):
    required = {"sample_id", "patient_id", "label"}
    if not required.issubset(metadata) or metadata.empty or len(values) != len(metadata):
        raise ValueError("Inputs and metadata are not aligned")
    if metadata[list(required)].isna().any().any() or metadata.sample_id.duplicated().any():
        raise ValueError("Missing IDs or duplicate samples")
    if not metadata.label.isin([0, 1]).all():
        raise ValueError("Labels must be binary")
    if metadata.groupby("patient_id").label.nunique().max() != 1:
        raise ValueError("Inconsistent patient labels")
    if np.isinf(values).any():
        raise ValueError("Infinite inputs")
    if not {"patient_id", "label", "outer_fold"}.issubset(splits) or splits.empty:
        raise ValueError("Incomplete outer split table")
    if splits.isna().any().any() or splits.outer_fold.nunique() < 2:
        raise ValueError("At least two complete outer folds are required")
    validate_outer_splits(splits, n_splits=splits.outer_fold.nunique())
    patients = metadata[["patient_id", "label"]].drop_duplicates().sort_values("patient_id")
    reference = splits[["patient_id", "label"]].sort_values("patient_id")
    if not patients.reset_index(drop=True).equals(reference.reset_index(drop=True)):
        raise ValueError("Splits do not cover exactly the same labeled patients")


def _assignments(metadata, folds, seed):
    patients = metadata[["patient_id", "label"]].drop_duplicates()
    if folds < 2 or patients.label.value_counts().min() < folds:
        raise ValueError("Insufficient patients per class for inner folds")
    assignments = _inner_assignments(metadata, folds, seed)
    return metadata.patient_id.map(assignments).to_numpy(), patients.assign(
        inner_fold=patients.patient_id.map(assignments)
    )


def _annotate(frame, **fields):
    return frame.assign(**fields)


def _raw_frame(metadata, scores):
    return metadata[["sample_id", "patient_id", "label"]].assign(raw_score=np.asarray(scores))


def _feature_audit(estimator, values, **fields):
    support = estimator.named_steps["select"].get_support()
    return {
        **fields, "input_columns": values.shape[1],
        "selected_columns": int(support.sum()),
        "retained_indices": json.dumps(np.flatnonzero(support).tolist()),
        "missing_value_count": int(np.isnan(values).sum()),
        "imputation_needed": bool(np.isnan(values).any()),
        "all_missing_indices": json.dumps(np.flatnonzero(np.isnan(values).all(axis=0)).tolist()),
    }


def _calibrate(result, internal, test, outer_fold, seed, isotonic):
    policies = [("sigmoid", IMAGE_MEAN), ("sigmoid", SCORE_MEAN)]
    if isotonic:
        policies.append(("isotonic", IMAGE_MEAN))
    calibrators = {}
    for method, aggregation in policies:
        with ResourceMeasurement() as measured:
            calibrator = PatientCalibrator(method, aggregation, seed).fit(internal)
        result.add("costs", [{"outer_fold": outer_fold, "stage": "calibration",
                              "calibration": method, "aggregation": aggregation, **measured.result}])
        result.add("calibration_diagnostics", [{"outer_fold": outer_fold, **calibrator.diagnostics}])
        key = f"{method}:{aggregation}"
        calibrators[key] = calibrator
        if calibrator.diagnostics["status"] != "ok":
            continue
        images, patients = calibrator.predict(test)
        primary = method == "sigmoid" and aggregation == IMAGE_MEAN
        suffix = "" if primary else "_sensitivity"
        result.add(f"predictions_image{suffix}", images)
        result.add(f"predictions_patient{suffix}", patients)
        result.add("metrics_by_fold", [{
            "outer_fold": outer_fold, "calibration": method, "aggregation": aggregation,
            **binary_metrics(patients.label, patients.probability, patients.prediction),
        }])
    return calibrators


def _finish(result, metadata):
    tables = result.tables()
    for name, identity in [("predictions_image", "sample_id"), ("predictions_patient", "patient_id")]:
        actual = tables[name]
        expected = metadata[identity].unique()
        if actual[identity].duplicated().any() or set(actual[identity]) != set(expected):
            raise RuntimeError("Incomplete or duplicated outer predictions")
    return result


def _development_mask(metadata, assignments, outer, development_patients):
    available = assignments != outer
    if development_patients is None:
        return available
    selected = set(development_patients[outer])
    if not selected or not selected.issubset(metadata.loc[available, "patient_id"]):
        raise ValueError("Development subset contains an unavailable patient")
    return available & metadata.patient_id.isin(selected).to_numpy()


def run_classical_closure(
    features: np.ndarray, metadata: pd.DataFrame, splits: pd.DataFrame, family: str,
    seed: int = 20260619, inner_folds: int = 3, isotonic: bool = True,
    candidates: list[dict] | None = None,
    on_final: Callable | None = None,
    on_step: Callable | None = None, on_fold: Callable | None = None,
    development_patients: dict | None = None,
) -> ClosureResult:
    validate_inputs(features, metadata, splits)
    if features.ndim != 2:
        raise ValueError("Features must be a matrix")
    candidates = PARAMETER_GRIDS[family] if candidates is None else candidates
    if not candidates:
        raise ValueError("No parameter candidates")
    metadata = metadata.reset_index(drop=True)
    assignments = metadata.patient_id.map(splits.set_index("patient_id").outer_fold).to_numpy()
    result = ClosureResult()
    for outer in sorted(splits.outer_fold.unique()):
        outer = int(outer)
        test_mask = assignments == outer
        development_mask = _development_mask(metadata, assignments, outer, development_patients)
        x = features[development_mask]
        development = metadata.loc[development_mask].reset_index(drop=True)
        candidate_rows = []

        def inner_predictions(parameters, candidate, stage, inner_seed):
            assigned, split_rows = _assignments(development, inner_folds, inner_seed)
            result.add("inner_splits", _annotate(split_rows, outer_fold=outer, stage=stage, candidate=candidate))
            parts = []
            for inner in range(inner_folds):
                if on_step:
                    on_step({"outer_fold": outer, "inner_fold": inner, "stage": stage, "candidate": candidate})
                validation_mask = assigned == inner
                estimator = make_estimator(family, parameters, inner_seed + inner, select_features=True)
                with ResourceMeasurement() as measured:
                    _fit(estimator, x[~validation_mask], development.loc[~validation_mask])
                fields = {"outer_fold": outer, "inner_fold": inner, "candidate": candidate, "stage": stage}
                result.add("costs", [{**fields, **measured.result}])
                result.add("feature_selection", [_feature_audit(estimator, x[~validation_mask], **fields)])
                part = _annotate(_raw_frame(development.loc[validation_mask],
                                           _raw_scores(estimator, x[validation_mask])), **fields)
                parts.append(part)
            return pd.concat(parts, ignore_index=True)

        candidate_predictions = []
        for index, parameters in enumerate(candidates):
            frame = inner_predictions(parameters, index, "selection", seed + outer * 100)
            patients = patient_scores(frame)
            candidate_predictions.append(frame)
            candidate_rows.append({"outer_fold": outer, "candidate": index,
                                   "parameters": json.dumps(parameters, sort_keys=True),
                                   "inner_patient_auroc": roc_auc_score(patients.label, patients.raw_score)})
        best = int(np.argmax([row["inner_patient_auroc"] for row in candidate_rows]))
        for row in candidate_rows:
            row["selected"] = row["candidate"] == best
        result.add("tuning", candidate_rows)
        for index, frame in enumerate(candidate_predictions):
            result.add("internal_predictions_image", frame.assign(selected=index == best))
        internal = inner_predictions(candidates[best], best, "calibration", seed + outer * 1000)
        result.add("internal_predictions_image", internal.assign(selected=True))
        result.add("internal_predictions_patient", _annotate(patient_scores(internal),
                   outer_fold=outer, stage="calibration", candidate=best))
        estimator = make_estimator(family, candidates[best], seed + outer, select_features=True)
        if on_step:
            on_step({"outer_fold": outer, "stage": "outer_final", "candidate": best})
        with ResourceMeasurement() as measured:
            _fit(estimator, x, development)
        fields = {"outer_fold": outer, "inner_fold": -1, "candidate": best, "stage": "outer_final"}
        result.add("costs", [{**fields, **measured.result}])
        result.add("feature_selection", [_feature_audit(estimator, x, **fields)])
        with ResourceMeasurement() as inference:
            test = _raw_frame(metadata.loc[test_mask], _raw_scores(estimator, features[test_mask]))
        test["outer_fold"] = outer
        result.add("costs", [{"outer_fold": outer, "stage": "outer_prediction", **inference.result}])
        calibrators = _calibrate(result, internal, test, outer, seed, isotonic)
        if on_fold:
            on_fold(outer, result.tables())
        if on_final:
            on_final(outer, estimator, calibrators, features[test_mask])
    return _finish(result, metadata)


def run_deep_closure(
    images: np.ndarray, metadata: pd.DataFrame, splits: pd.DataFrame, architecture: str,
    seed: int = 20260619, inner_folds: int = 3, isotonic: bool = True,
    candidates: list[dict] | None = None, batch_size: int = 32,
    head_epochs: int = 3, finetune_epochs: int = 7, patience: int = 3,
    encoder_checkpoint=None, on_final: Callable | None = None,
    on_step: Callable | None = None, on_fold: Callable | None = None,
    development_patients: dict | None = None,
) -> ClosureResult:
    validate_inputs(images, metadata, splits)
    if images.ndim != 3 or not np.isfinite(images).all():
        raise ValueError("Images must be finite grayscale arrays")
    candidates = DEEP_CANDIDATES if candidates is None else candidates
    if not candidates:
        raise ValueError("No parameter candidates")
    metadata = metadata.reset_index(drop=True)
    assignments = metadata.patient_id.map(splits.set_index("patient_id").outer_fold).to_numpy()
    result = ClosureResult()
    for outer in sorted(splits.outer_fold.unique()):
        outer = int(outer)
        test_mask = assignments == outer
        development_mask = _development_mask(metadata, assignments, outer, development_patients)
        x = images[development_mask]
        development = metadata.loc[development_mask].reset_index(drop=True)
        test_metadata = metadata.loc[test_mask].reset_index(drop=True)
        assigned, split_rows = _assignments(development, inner_folds, seed + outer * 100)
        result.add("inner_splits", _annotate(split_rows, outer_fold=outer, stage="selection"))
        candidate_rows, candidate_predictions, candidate_epochs = [], [], []
        for index, parameters in enumerate(candidates):
            parts, epochs = [], []
            for inner in range(inner_folds):
                if on_step:
                    on_step({"outer_fold": outer, "inner_fold": inner, "stage": "selection", "candidate": index})
                training = np.flatnonzero(assigned != inner)
                validation = np.flatnonzero(assigned == inner)
                with ResourceMeasurement(cuda=True) as measured:
                    trained = train_model(
                        architecture, x, development, training, validation, batch_size,
                        head_epochs, finetune_epochs, patience, seed + outer * 100 + inner,
                        encoder_checkpoint=encoder_checkpoint, **parameters,
                    )
                fields = {"outer_fold": outer, "inner_fold": inner, "candidate": index, "stage": "selection"}
                result.add("costs", [{**fields, **measured.result}])
                result.add("training_history", _annotate(trained.history, **fields))
                frame = predict_logits(trained.model, prediction_loader(x, development, validation, batch_size))
                parts.append(_annotate(frame.rename(columns={"logit": "raw_score"}), **fields))
                epochs.append(trained.best_epoch + 1)
                del trained
                torch.cuda.empty_cache()
            internal = pd.concat(parts, ignore_index=True)
            patients = patient_scores(internal)
            candidate_predictions.append(internal)
            candidate_epochs.append(epochs)
            candidate_rows.append({"outer_fold": outer, "candidate": index,
                "parameters": json.dumps(parameters, sort_keys=True),
                "inner_patient_auroc": roc_auc_score(patients.label, patients.raw_score),
                "inner_best_epochs": json.dumps(epochs)})
        best = int(np.argmax([row["inner_patient_auroc"] for row in candidate_rows]))
        final_epochs = max(head_epochs, int(np.median(candidate_epochs[best])))
        for row in candidate_rows:
            row.update(selected=row["candidate"] == best, selected_final_epochs=final_epochs)
        result.add("tuning", candidate_rows)
        for index, frame in enumerate(candidate_predictions):
            result.add("internal_predictions_image", frame.assign(selected=index == best))
        internal = candidate_predictions[best]
        result.add("internal_predictions_patient", _annotate(patient_scores(internal),
                   outer_fold=outer, stage="calibration", candidate=best))
        if on_step:
            on_step({"outer_fold": outer, "stage": "outer_final", "candidate": best})
        with ResourceMeasurement(cuda=True) as measured:
            final = train_model(
                architecture, x, development, np.arange(len(x)), None, batch_size,
                head_epochs, finetune_epochs, patience, seed + outer * 1000,
                fixed_epochs=final_epochs, encoder_checkpoint=encoder_checkpoint, **candidates[best],
            )
        result.add("costs", [{"outer_fold": outer, "stage": "outer_final", **measured.result}])
        result.add("training_history", _annotate(final.history, outer_fold=outer,
                   inner_fold=-1, candidate=best, stage="outer_final"))
        with ResourceMeasurement(cuda=True) as inference:
            test = predict_logits(final.model, prediction_loader(images[test_mask], test_metadata,
                                  np.arange(len(test_metadata)), batch_size))
        test = test.rename(columns={"logit": "raw_score"}).assign(outer_fold=outer)
        result.add("costs", [{"outer_fold": outer, "stage": "outer_prediction", **inference.result}])
        calibrators = _calibrate(result, internal, test, outer, seed, isotonic)
        if on_fold:
            on_fold(outer, result.tables())
        if on_final:
            on_final(outer, final.model, calibrators, images[test_mask])
        del final
        torch.cuda.empty_cache()
    return _finish(result, metadata)
