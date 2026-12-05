import pandas as pd

from nafld_benchmark.splits import make_outer_splits, split_hash


def test_patient_splits_are_reproducible_and_stratified() -> None:
    rows = []
    for patient in range(55):
        label = int(patient >= 17)
        for image in range(10):
            rows.append(
                {
                    "patient_id": f"p{patient:03d}",
                    "sample_id": f"p{patient:03d}-{image}",
                    "label": label,
                }
            )
    manifest = pd.DataFrame(rows)
    first = make_outer_splits(manifest)
    second = make_outer_splits(manifest)
    assert split_hash(first) == split_hash(second)
    assert len(first) == 55
    assert first.groupby("outer_fold")["patient_id"].nunique().sum() == 55
    assert (first.groupby("outer_fold")["label"].nunique() == 2).all()
