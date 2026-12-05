from pathlib import Path

import numpy as np
import pytest

from nafld_benchmark.data import load_byra, preprocess_byra_sector, sample_manifest
from nafld_benchmark.features import extract_hog, extract_lbp, extract_radiomics


BYRA_PATH = Path(
    "datasets/raw/byra_2018/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat"
)


@pytest.mark.skipif(not BYRA_PATH.exists(), reason="Byra raw dataset is not local")
def test_byra_load_and_preprocessing() -> None:
    samples = load_byra(BYRA_PATH)
    assert len(samples) == 550
    assert len({sample.patient_id for sample in samples}) == 55
    image, mask = preprocess_byra_sector(samples[0].image)
    assert image.shape == (224, 224)
    assert mask.shape == (224, 224)
    assert image.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})
    assert 0.35 < mask.mean() < 0.9
    assert np.all(image[mask == 0] == 0)

    manifest = sample_manifest(samples)
    assert len(manifest) == 550
    assert manifest["pixel_sha256"].nunique() == 544
    assert (manifest["duplicate_count"] > 1).sum() == 12


@pytest.mark.skipif(not BYRA_PATH.exists(), reason="Byra raw dataset is not local")
def test_all_classical_feature_families() -> None:
    sample = load_byra(BYRA_PATH)[0]
    image, mask = preprocess_byra_sector(sample.image)
    lbp, lbp_names = extract_lbp(image, mask)
    hog, hog_names = extract_hog(image, mask)
    radiomics, radiomics_names = extract_radiomics(
        image, mask, "configs/radiomics_byra.yaml"
    )
    assert lbp.shape == (54,)
    assert hog.shape == (6084,)
    assert radiomics.shape == (93,)
    assert len(lbp_names) == len(lbp)
    assert len(hog_names) == len(hog)
    assert len(radiomics_names) == len(radiomics)
    assert np.isfinite(radiomics).all()
