import pandas as pd
import pytest

from nafld_benchmark.tracking import file_sha256
from scripts.run_plan_oof_attribution import representative_indices, verified_file


def test_representative_selected_by_patient_mean():
    rows = pd.DataFrame({"patient_id": ["a", "a", "a", "b", "b", "b"],
                         "probability": [.1, .4, .8, .9, .8, .1]})
    assert representative_indices(rows) == {"a": 1, "b": 4}


def test_fold_artifact_stays_within_root_and_matches_hash(tmp_path):
    artifact = tmp_path / "checkpoint.pt"
    artifact.write_bytes(b"fixture")
    expected = file_sha256(artifact)
    assert verified_file(tmp_path, "checkpoint.pt", expected) == artifact
    with pytest.raises(ValueError, match="Fingerprint"):
        verified_file(tmp_path, "checkpoint.pt", "bad")
    with pytest.raises(ValueError):
        verified_file(tmp_path / "child", "../checkpoint.pt", expected)


@pytest.mark.parametrize("architecture", ["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
def test_gradcam_target_produces_a_heatmap_for_each_network(architecture):
    import torch
    from nafld_benchmark.deep import create_model
    from nafld_benchmark.explainability import GradCam
    from scripts.run_plan_oof_attribution import gradcam_target

    base = create_model(architecture, imagenet=False).eval()
    layer, name = gradcam_target(base, architecture)
    assert name == ("layer4" if architecture == "resnet18" else "features[-1]")
    cam = GradCam(base, layer)
    try:
        result = cam(torch.rand(1, 3, 224, 224))
    finally:
        cam.close()
    assert result.heatmap.shape == (224, 224)
