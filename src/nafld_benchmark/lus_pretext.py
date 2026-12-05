from __future__ import annotations

import copy
import io
import json
import os
import random
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import Dataset
from torchvision import models
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from .pretraining import build_full_lus_manifest


GALLBLADDER_LABELS = {"GB", "\u80c6\u56ca"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_lus_annotation_manifest(
    zip_path: str | Path,
    seed: int = 20260619,
    validation_fraction: float = 0.2,
) -> pd.DataFrame:
    manifest = build_full_lus_manifest(zip_path, seed, validation_fraction)
    mask_paths = []
    json_paths = []
    has_liver = []
    annotation_labels = []
    with ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for image_path in manifest["path"]:
            stem = image_path.rsplit(".", 1)[0]
            mask_path = f"{stem}.png"
            json_path = f"{stem}.json"
            if mask_path not in names or json_path not in names:
                raise ValueError(f"Missing annotation companion for {image_path}")
            annotation = json.loads(archive.read(json_path))
            labels = [str(shape.get("label", "")) for shape in annotation.get("shapes", [])]
            if not labels:
                raise ValueError(f"Annotation without shapes: {json_path}")
            mask_paths.append(mask_path)
            json_paths.append(json_path)
            has_liver.append(any(label not in GALLBLADDER_LABELS for label in labels))
            annotation_labels.append("|".join(sorted(labels)))
    result = manifest.copy()
    result["mask_path"] = mask_paths
    result["json_path"] = json_paths
    result["has_liver_mask"] = has_liver
    result["annotation_labels"] = annotation_labels
    return result


def decode_lus_sample(
    archive: ZipFile, image_path: str, mask_path: str
) -> tuple[Image.Image, Image.Image, Image.Image]:
    image = Image.open(io.BytesIO(archive.read(image_path))).convert("L")
    annotation = Image.open(io.BytesIO(archive.read(mask_path))).convert("RGB")
    if annotation.size != image.size:
        raise ValueError(f"Image/mask size mismatch: {image_path}")
    array = np.asarray(annotation)
    liver = Image.fromarray(np.uint8(array[..., 0] > 0) * 255)
    roi = Image.fromarray(np.uint8(np.any(array > 0, axis=2)) * 255)
    if roi.getbbox() is None:
        raise ValueError(f"Empty anatomical annotation: {mask_path}")
    return image, liver, roi


def crop_to_roi(
    image: Image.Image,
    roi: Image.Image,
    *companions: Image.Image,
    margin_fraction: float = 0.08,
) -> tuple[Image.Image, ...]:
    bbox = roi.getbbox()
    if bbox is None:
        raise ValueError("Cannot crop an empty ROI")
    left, top, right, bottom = bbox
    margin = round(max(right - left, bottom - top) * margin_fraction)
    box = (
        max(0, left - margin),
        max(0, top - margin),
        min(image.width, right + margin),
        min(image.height, bottom + margin),
    )
    return tuple(item.crop(box) for item in (image, *companions))


def annotation_manifest_hash(manifest: pd.DataFrame) -> str:
    canonical = manifest[["sample_id", "path", "mask_path"]].to_csv(
        index=False, lineterminator="\n"
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def ensure_lus_roi_cache(
    zip_path: str | Path,
    manifest: pd.DataFrame,
    cache_dir: str | Path,
    image_size: int = 224,
) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_path = cache_dir / "images.npy"
    mask_path = cache_dir / "liver_masks.npy"
    metadata_path = cache_dir / "metadata.json"
    expected = {
        "manifest_sha256": annotation_manifest_hash(manifest),
        "samples": int(len(manifest)),
        "image_size": int(image_size),
        "mask_encoding": "numpy.packbits_last_axis",
        "source_zip_bytes": int(Path(zip_path).stat().st_size),
    }
    if image_path.exists() and mask_path.exists() and metadata_path.exists():
        observed = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(observed.get(key) == value for key, value in expected.items()):
            images = np.load(image_path, mmap_mode="r")
            masks = np.load(mask_path, mmap_mode="r")
            image_shape = (len(manifest), image_size, image_size)
            mask_shape = (len(manifest), image_size, (image_size + 7) // 8)
            if images.shape == image_shape and masks.shape == mask_shape:
                return observed

    temporary_image = cache_dir / "images.partial.npy"
    temporary_mask = cache_dir / "liver_masks.partial.npy"
    temporary_image.unlink(missing_ok=True)
    temporary_mask.unlink(missing_ok=True)
    images = np.lib.format.open_memmap(
        temporary_image,
        mode="w+",
        dtype=np.uint8,
        shape=(len(manifest), image_size, image_size),
    )
    masks = np.lib.format.open_memmap(
        temporary_mask,
        mode="w+",
        dtype=np.uint8,
        shape=(len(manifest), image_size, (image_size + 7) // 8),
    )
    with ZipFile(zip_path) as archive:
        for index, row in manifest.reset_index(drop=True).iterrows():
            image, liver, roi = decode_lus_sample(archive, row.path, row.mask_path)
            image, liver = crop_to_roi(image, roi, liver)
            images[index] = np.asarray(
                image.resize((image_size, image_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            mask_array = np.asarray(
                liver.resize((image_size, image_size), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            masks[index] = np.packbits(mask_array > 0, axis=1)
            if (index + 1) % 1000 == 0:
                print(f"roi_cache={index + 1}/{len(manifest)}", flush=True)
    images.flush()
    masks.flush()
    del images, masks
    os.replace(temporary_image, image_path)
    os.replace(temporary_mask, mask_path)
    metadata_path.write_text(json.dumps(expected, indent=2, sort_keys=True), encoding="utf-8")
    return expected


def _normalize(image: Image.Image) -> torch.Tensor:
    tensor = tvf.to_tensor(image.convert("RGB"))
    return tvf.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


def _paired_view(
    image: Image.Image,
    mask: Image.Image,
    training: bool,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if training:
        scale = random.uniform(0.82, 1.0)
        crop_width = max(2, round(image.width * scale))
        crop_height = max(2, round(image.height * scale))
        left = random.randint(0, max(0, image.width - crop_width))
        top = random.randint(0, max(0, image.height - crop_height))
        image = tvf.resized_crop(
            image,
            top,
            left,
            crop_height,
            crop_width,
            [image_size, image_size],
            InterpolationMode.BILINEAR,
            antialias=True,
        )
        mask = tvf.resized_crop(
            mask,
            top,
            left,
            crop_height,
            crop_width,
            [image_size, image_size],
            InterpolationMode.NEAREST,
        )
        if random.random() < 0.5:
            image = tvf.hflip(image)
            mask = tvf.hflip(mask)
        angle = random.uniform(-5.0, 5.0)
        image = tvf.rotate(image, angle, InterpolationMode.BILINEAR, fill=0)
        mask = tvf.rotate(mask, angle, InterpolationMode.NEAREST, fill=0)
        image = tvf.adjust_brightness(image, random.uniform(0.9, 1.1))
        image = tvf.adjust_contrast(image, random.uniform(0.9, 1.1))
        if random.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.8)))
    else:
        image = tvf.resize(
            image, [image_size, image_size], InterpolationMode.BILINEAR, antialias=True
        )
        mask = tvf.resize(mask, [image_size, image_size], InterpolationMode.NEAREST)
    mask_tensor = (tvf.to_tensor(mask) > 0.5).float()
    return _normalize(image), mask_tensor


class LUSPretextDataset(Dataset):
    def __init__(
        self,
        zip_path: str | Path,
        rows: pd.DataFrame,
        task: str,
        training: bool,
        image_size: int = 224,
    ) -> None:
        if task not in {"ssl", "segmentation", "multitask", "representation"}:
            raise ValueError(f"Unknown LUS pretext task: {task}")
        self.zip_path = Path(zip_path)
        self.rows = rows.reset_index(drop=True)
        self.task = task
        self.training = training
        self.image_size = image_size
        self.archive: ZipFile | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def _sample(self, index: int) -> tuple[Image.Image, Image.Image]:
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
        row = self.rows.iloc[index]
        image, liver, roi = decode_lus_sample(self.archive, row.path, row.mask_path)
        image, liver = crop_to_roi(image, roi, liver)
        return image, liver

    def __getitem__(self, index: int):
        image, liver = self._sample(index)
        if self.task == "representation":
            view, _ = _paired_view(image, liver, False, self.image_size)
            return view, index
        if self.task == "segmentation":
            view, mask = _paired_view(image, liver, self.training, self.image_size)
            return view, mask, index
        first, first_mask = _paired_view(image, liver, self.training, self.image_size)
        second, _ = _paired_view(image, liver, self.training, self.image_size)
        if self.task == "ssl":
            return first, second, index
        valid = torch.tensor(float(self.rows.iloc[index].has_liver_mask))
        return first, second, first_mask, valid, index


class CachedLUSPretextDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        rows: pd.DataFrame,
        task: str,
        training: bool,
        image_size: int = 224,
    ) -> None:
        if task not in {"ssl", "segmentation", "multitask", "representation"}:
            raise ValueError(f"Unknown LUS pretext task: {task}")
        if "cache_index" not in rows:
            raise ValueError("Cached LUS rows require cache_index")
        self.cache_dir = Path(cache_dir)
        self.rows = rows.reset_index(drop=True)
        self.task = task
        self.training = training
        self.image_size = image_size
        self.images = None
        self.masks = None

    def __len__(self) -> int:
        return len(self.rows)

    def _arrays(self):
        if self.images is None:
            self.images = np.load(self.cache_dir / "images.npy", mmap_mode="r")
            self.masks = np.load(self.cache_dir / "liver_masks.npy", mmap_mode="r")
        return self.images, self.masks

    def __getitem__(self, index: int):
        images, masks = self._arrays()
        cache_index = int(self.rows.iloc[index].cache_index)
        image = Image.fromarray(np.asarray(images[cache_index]))
        packed_mask = np.asarray(masks[cache_index])
        liver_array = np.unpackbits(
            packed_mask, axis=1, count=self.image_size
        ).astype(np.uint8) * 255
        liver = Image.fromarray(liver_array)
        if self.task == "representation":
            view, _ = _paired_view(image, liver, False, self.image_size)
            return view, index
        if self.task == "segmentation":
            view, mask = _paired_view(image, liver, self.training, self.image_size)
            return view, mask, index
        first, first_mask = _paired_view(image, liver, self.training, self.image_size)
        second, _ = _paired_view(image, liver, self.training, self.image_size)
        if self.task == "ssl":
            return first, second, index
        valid = torch.tensor(float(self.rows.iloc[index].has_liver_mask))
        return first, second, first_mask, valid, index


def _resnet_features(
    encoder: nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x0 = encoder.relu(encoder.bn1(encoder.conv1(images)))
    x = encoder.maxpool(x0)
    x1 = encoder.layer1(x)
    x2 = encoder.layer2(x1)
    x3 = encoder.layer3(x2)
    x4 = encoder.layer4(x3)
    return x0, x1, x2, x3, x4


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = nnf.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convolution(torch.cat([value, skip], dim=1))


class LiverDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block3 = DecoderBlock(512, 256, 256)
        self.block2 = DecoderBlock(256, 128, 128)
        self.block1 = DecoderBlock(128, 64, 64)
        self.block0 = DecoderBlock(64, 64, 32)
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        x0, x1, x2, x3, x4 = features
        value = self.block3(x4, x3)
        value = self.block2(value, x2)
        value = self.block1(value, x1)
        value = self.block0(value, x0)
        value = nnf.interpolate(value, size=output_size, mode="bilinear", align_corners=False)
        return self.final(value)


def _resnet18(imagenet: bool) -> nn.Module:
    return models.resnet18(weights=models.ResNet18_Weights.DEFAULT if imagenet else None)


class ResNet18Segmenter(nn.Module):
    def __init__(self, imagenet: bool = True) -> None:
        super().__init__()
        self.encoder = _resnet18(imagenet)
        self.decoder = LiverDecoder()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(_resnet_features(self.encoder, images), images.shape[-2:])


class MoCoResNet18(nn.Module):
    def __init__(
        self,
        imagenet: bool = True,
        projection_dim: int = 128,
        queue_size: int = 4096,
        momentum: float = 0.999,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.query = _resnet18(imagenet)
        self.query.fc = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, projection_dim)
        )
        self.key = copy.deepcopy(self.query)
        for parameter in self.key.parameters():
            parameter.requires_grad = False
        self.momentum = momentum
        self.temperature = temperature
        queue = nnf.normalize(torch.randn(projection_dim, queue_size), dim=0)
        self.register_buffer("queue", queue)
        self.register_buffer("queue_pointer", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self) -> None:
        for query, key in zip(self.query.parameters(), self.key.parameters()):
            key.data.mul_(self.momentum).add_(query.data, alpha=1 - self.momentum)

    @torch.no_grad()
    def _enqueue(self, keys: torch.Tensor) -> None:
        count = keys.shape[0]
        size = self.queue.shape[1]
        pointer = int(self.queue_pointer.item())
        first = min(count, size - pointer)
        self.queue[:, pointer : pointer + first] = keys[:first].T
        remaining = count - first
        if remaining:
            self.queue[:, :remaining] = keys[first:].T
        self.queue_pointer[0] = (pointer + count) % size

    def forward(
        self, first: torch.Tensor, second: torch.Tensor, update_queue: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = nnf.normalize(self.query(first), dim=1)
        with torch.no_grad():
            if update_queue:
                self._momentum_update()
            key = nnf.normalize(self.key(second), dim=1)
        positive = torch.einsum("nc,nc->n", query, key).unsqueeze(1)
        negative = torch.einsum("nc,ck->nk", query, self.queue.clone().detach())
        logits = torch.cat([positive, negative], dim=1) / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        if update_queue:
            self._enqueue(key)
        return logits, labels


class MultitaskMoCoResNet18(MoCoResNet18):
    def __init__(self, imagenet: bool = True, **kwargs) -> None:
        super().__init__(imagenet=imagenet, **kwargs)
        self.decoder = LiverDecoder()

    def forward(
        self, first: torch.Tensor, second: torch.Tensor, update_queue: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = _resnet_features(self.query, first)
        pooled = torch.flatten(self.query.avgpool(features[-1]), 1)
        query = nnf.normalize(self.query.fc(pooled), dim=1)
        with torch.no_grad():
            if update_queue:
                self._momentum_update()
            key = nnf.normalize(self.key(second), dim=1)
        positive = torch.einsum("nc,nc->n", query, key).unsqueeze(1)
        negative = torch.einsum("nc,ck->nk", query, self.queue.clone().detach())
        logits = torch.cat([positive, negative], dim=1) / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        segmentation = self.decoder(features, first.shape[-2:])
        if update_queue:
            self._enqueue(key)
        return logits, labels, segmentation


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    per_pixel = nnf.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = per_pixel.flatten(1).mean(1)
    probability = torch.sigmoid(logits)
    intersection = (probability * target).flatten(1).sum(1)
    denominator = probability.flatten(1).sum(1) + target.flatten(1).sum(1)
    dice_loss = 1 - (2 * intersection + 1) / (denominator + 1)
    combined = bce + dice_loss
    if valid is None:
        return combined.mean()
    valid = valid.to(combined.dtype)
    return (combined * valid).sum() / valid.sum().clamp_min(1)


def binary_segmentation_scores(
    logits: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction = torch.sigmoid(logits) >= 0.5
    truth = target >= 0.5
    intersection = (prediction & truth).flatten(1).sum(1).float()
    prediction_sum = prediction.flatten(1).sum(1).float()
    truth_sum = truth.flatten(1).sum(1).float()
    union = (prediction | truth).flatten(1).sum(1).float()
    dice = (2 * intersection + 1) / (prediction_sum + truth_sum + 1)
    iou = (intersection + 1) / (union + 1)
    return dice, iou


def export_resnet18_encoder(model: nn.Module, task: str) -> dict[str, torch.Tensor]:
    encoder = model.encoder if task == "segmentation" else model.query
    return {
        key: value.detach().cpu()
        for key, value in encoder.state_dict().items()
        if not key.startswith("fc.")
    }


def representation_features(model: nn.Module, task: str, images: torch.Tensor) -> torch.Tensor:
    encoder = model.encoder if task == "segmentation" else model.query
    features = _resnet_features(encoder, images)[-1]
    return torch.flatten(encoder.avgpool(features), 1)
