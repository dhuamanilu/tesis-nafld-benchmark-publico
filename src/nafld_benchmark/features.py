from __future__ import annotations

from pathlib import Path
from typing import Sequence
from functools import lru_cache

import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_lbp(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    features: list[float] = []
    names: list[str] = []
    for radius, points in [(1, 8), (2, 16), (3, 24)]:
        lbp = local_binary_pattern(image, points, radius, method="uniform")
        values = lbp[mask > 0]
        bins = points + 2
        histogram, _ = np.histogram(values, bins=np.arange(bins + 1), density=False)
        histogram = histogram.astype(np.float64)
        histogram /= max(histogram.sum(), 1.0)
        features.extend(histogram.tolist())
        names.extend([f"lbp_r{radius}_bin_{index}" for index in range(bins)])
    return np.asarray(features, dtype=np.float32), names


def extract_hog(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    masked = image.copy()
    masked[mask == 0] = 0
    vector = hog(
        masked,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    return vector, [f"hog_{index:05d}" for index in range(len(vector))]


def extract_radiomics(
    image: np.ndarray, mask: np.ndarray, config_path: str | Path
) -> tuple[np.ndarray, list[str]]:
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError(
            "Radiomics requires SimpleITK and pyradiomics from requirements-benchmark.txt"
        ) from exc

    extractor = _radiomics_extractor(str(Path(config_path).resolve()))
    result = extractor.execute(
        sitk.GetImageFromArray(image.astype(np.float32)),
        sitk.GetImageFromArray(mask.astype(np.uint8)),
    )
    names = sorted(name for name in result if name.startswith("original_"))
    vector = np.asarray([float(result[name]) for name in names], dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Radiomics produced non-finite values")
    return vector, names


@lru_cache(maxsize=4)
def _radiomics_extractor(config_path: str):
    import logging

    import radiomics
    from radiomics import featureextractor

    radiomics.setVerbosity(logging.ERROR)
    return featureextractor.RadiomicsFeatureExtractor(config_path)


def combine_features(
    feature_sets: Sequence[tuple[np.ndarray, Sequence[str]]]
) -> tuple[np.ndarray, list[str]]:
    vectors = [values for values, _ in feature_sets]
    names = [name for _, family_names in feature_sets for name in family_names]
    return np.concatenate(vectors).astype(np.float32), names
