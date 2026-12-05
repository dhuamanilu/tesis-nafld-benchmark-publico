import numpy as np

from nafld_benchmark.artifact_control import artifact_feature_sets, mask_geometry_features


def test_mask_features_have_stable_shape() -> None:
    masks = np.zeros((3, 40, 40), dtype=np.uint8)
    masks[:, 5:35, 8:32] = 1
    features = artifact_feature_sets(masks)
    assert features["mask_geometry"][0].shape == (3, 38)
    assert features["mask_downsample"][0].shape == (3, 196)
    assert features["mask_combined"][0].shape == (3, 234)
    assert np.allclose(features["mask_geometry"][0][0], features["mask_geometry"][0][1])


def test_empty_mask_is_rejected() -> None:
    try:
        mask_geometry_features(np.zeros((20, 20), dtype=np.uint8))
    except ValueError as error:
        assert "empty" in str(error)
    else:
        raise AssertionError("Empty mask was accepted")
