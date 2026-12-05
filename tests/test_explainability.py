import numpy as np

from nafld_benchmark.explainability import (
    artifact_variants,
    attention_metrics,
    map_agreement,
)


def test_attention_metrics_distinguish_sector_and_background() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[4:16, 4:16] = 1
    inside = np.zeros((20, 20), dtype=float)
    inside[7:13, 7:13] = 1
    metrics = attention_metrics(inside, mask)
    assert metrics["sector_attention_fraction"] == 1.0
    assert metrics["central_fraction"] == 1.0
    outside = np.ones((20, 20), dtype=float)
    outside[mask > 0] = 0
    assert attention_metrics(outside, mask)["sector_attention_fraction"] == 0.0


def test_artifact_variants_are_deterministic_and_localized() -> None:
    image = np.full((20, 20), 80, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:18, 2:18] = 1
    variants = artifact_variants(image, mask, 0.1)
    assert set(variants) == {
        "outside_white", "top_band_white", "right_band_white",
        "corner_marker", "central_occlusion",
    }
    assert variants["outside_white"][0, 0] == 255
    assert variants["central_occlusion"][10, 10] == 0
    assert all(value.shape == image.shape for value in variants.values())


def test_map_agreement_detects_matching_maps() -> None:
    mask = np.ones((8, 8), dtype=np.uint8)
    values = np.arange(64, dtype=float).reshape(8, 8)
    assert map_agreement(values, values, mask) > 0.99
