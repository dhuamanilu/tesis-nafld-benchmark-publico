import io
import json
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from nafld_benchmark.deep import create_model
from nafld_benchmark.lus_pretext import (
    CachedLUSPretextDataset,
    LUSPretextDataset,
    MoCoResNet18,
    MultitaskMoCoResNet18,
    ResNet18Segmenter,
    build_lus_annotation_manifest,
    export_resnet18_encoder,
    ensure_lus_roi_cache,
    segmentation_loss,
)
from nafld_benchmark.pretraining import LUS_VIEWS


def image_bytes(mode, array, file_format):
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    assert image.mode == mode
    image.save(buffer, format=file_format)
    return buffer.getvalue()


def synthetic_lus_zip(path):
    image = np.full((48, 64), 100, dtype=np.uint8)
    liver = np.zeros((48, 64, 3), dtype=np.uint8)
    liver[8:40, 10:54] = 255
    gallbladder = np.zeros((48, 64, 3), dtype=np.uint8)
    gallbladder[12:30, 20:40, 1] = 255
    with ZipFile(path, "w") as archive:
        for patient in range(10):
            for view in LUS_VIEWS:
                stem = f"Patient_{patient:04d}/{view}/sample"
                only_gallbladder = patient == 0 and view == "GBH"
                mask = gallbladder if only_gallbladder else liver
                label = "GB" if only_gallbladder else "Live"
                archive.writestr(f"{stem}.jpg", image_bytes("L", image, "JPEG"))
                archive.writestr(f"{stem}.png", image_bytes("RGB", mask, "PNG"))
                archive.writestr(
                    f"{stem}.json",
                    json.dumps(
                        {
                            "shapes": [{"label": label, "shape_type": "polygon", "points": []}],
                            "imageWidth": 64,
                            "imageHeight": 48,
                        }
                    ),
                )


def test_annotation_manifest_and_zip_datasets(tmp_path):
    zip_path = tmp_path / "lus.zip"
    synthetic_lus_zip(zip_path)
    manifest = build_lus_annotation_manifest(zip_path, seed=7, validation_fraction=0.2)
    assert len(manifest) == 70
    assert manifest.patient_id.nunique() == 10
    assert int(manifest.has_liver_mask.sum()) == 69
    assert manifest.groupby("patient_id").split.nunique().max() == 1
    manifest["cache_index"] = np.arange(len(manifest))
    cache_dir = tmp_path / "cache"
    metadata = ensure_lus_roi_cache(zip_path, manifest, cache_dir, image_size=64)
    assert metadata["samples"] == 70
    cached = CachedLUSPretextDataset(
        cache_dir, manifest.head(2), "ssl", False, image_size=64
    )
    cached_first, cached_second, _ = cached[0]
    assert cached_first.shape == cached_second.shape == (3, 64, 64)

    ssl = LUSPretextDataset(zip_path, manifest.head(2), "ssl", False, image_size=64)
    first, second, index = ssl[0]
    assert first.shape == second.shape == (3, 64, 64)
    assert index == 0

    segment = LUSPretextDataset(
        zip_path, manifest[manifest.has_liver_mask].head(1), "segmentation", False, 64
    )
    image, mask, _ = segment[0]
    assert image.shape == (3, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert mask.sum() > 0


def test_pretext_models_export_resnet_encoder():
    images = torch.randn(2, 3, 64, 64)
    segmenter = ResNet18Segmenter(imagenet=False)
    segmentation = segmenter(images)
    assert segmentation.shape == (2, 1, 64, 64)
    assert torch.isfinite(segmentation_loss(segmentation, torch.zeros_like(segmentation)))

    moco = MoCoResNet18(imagenet=False, projection_dim=16, queue_size=32)
    logits, labels = moco(images, images)
    assert logits.shape == (2, 33)
    assert labels.tolist() == [0, 0]
    assert int(moco.queue_pointer.item()) == 2
    torch.nn.functional.cross_entropy(logits, labels).backward()

    multitask = MultitaskMoCoResNet18(
        imagenet=False, projection_dim=16, queue_size=32
    )
    logits, labels, segmentation = multitask(images, images)
    assert logits.shape == (2, 33)
    assert segmentation.shape == (2, 1, 64, 64)
    state = export_resnet18_encoder(multitask, "multitask")
    assert "conv1.weight" in state
    assert all(not key.startswith("fc.") for key in state)
    byra_model = create_model("resnet18", imagenet=False)
    incompatible = byra_model.load_state_dict(state, strict=False)
    assert not incompatible.unexpected_keys
    assert set(incompatible.missing_keys) == {"fc.weight", "fc.bias"}
