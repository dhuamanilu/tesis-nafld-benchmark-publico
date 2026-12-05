from pathlib import Path

import pytest

from nafld_benchmark.pretraining import (
    LUS_VIEWS,
    build_full_lus_manifest,
    lus_subject_split_hash,
)


LUS_PATH = Path("datasets/raw/lus_7seg/LUS-7Seg_Data.zip")


@pytest.mark.skipif(not LUS_PATH.exists(), reason="LUS-7Seg ZIP is not local")
def test_full_lus_manifest_uses_every_image_and_groups_subjects() -> None:
    first = build_full_lus_manifest(LUS_PATH)
    second = build_full_lus_manifest(LUS_PATH)
    assert len(first) == 10_507
    assert first["patient_id"].nunique() == 2_415
    assert set(first["view"]) == set(LUS_VIEWS)
    assert first.groupby("patient_id")["split"].nunique().max() == 1
    assert first[first.split == "train"]["patient_id"].nunique() == 1_932
    assert first[first.split == "validation"]["patient_id"].nunique() == 483
    assert lus_subject_split_hash(first) == lus_subject_split_hash(second)
