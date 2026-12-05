from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_outer_splits(
    manifest: pd.DataFrame, n_splits: int = 5, seed: int = 20260619
) -> pd.DataFrame:
    patient_table = (
        manifest[["patient_id", "label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    if patient_table.groupby("patient_id")["label"].nunique().max() != 1:
        raise ValueError("A patient has more than one label")

    patient_table["outer_fold"] = -1
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, test_indices) in enumerate(
        splitter.split(patient_table["patient_id"], patient_table["label"])
    ):
        patient_table.loc[test_indices, "outer_fold"] = fold
    validate_outer_splits(patient_table, n_splits)
    return patient_table


def validate_outer_splits(splits: pd.DataFrame, n_splits: int = 5) -> None:
    required = {"patient_id", "label", "outer_fold"}
    if not required.issubset(splits.columns):
        raise ValueError(f"Missing split columns: {sorted(required - set(splits.columns))}")
    if splits["patient_id"].duplicated().any():
        raise ValueError("A patient appears more than once in the split table")
    if set(splits["outer_fold"]) != set(range(n_splits)):
        raise ValueError("Outer fold identifiers are incomplete")
    class_counts = splits.groupby("outer_fold")["label"].nunique()
    if (class_counts < 2).any():
        raise ValueError("At least one outer fold is missing a class")


def split_hash(splits: pd.DataFrame) -> str:
    canonical = splits.sort_values("patient_id").to_csv(index=False, lineterminator="\n")
    return sha256(canonical.encode("utf-8")).hexdigest()


def save_splits(splits: pd.DataFrame, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.sort_values("patient_id").to_csv(path, index=False, lineterminator="\n")
    return split_hash(splits)
