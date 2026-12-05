from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def image_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    values = np.asarray(images, dtype=np.float32)
    if values.ndim == 2:
        values = values[None, ...]
    values = values[:, None, :, :] / 255.0
    values = np.repeat(values, 3, axis=1)
    values = (values - IMAGENET_MEAN[None, :, None, None]) / IMAGENET_STD[None, :, None, None]
    return torch.from_numpy(values).to(device)


@dataclass
class GradCamResult:
    logit: float
    probability: float
    heatmap: np.ndarray


class GradCam:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, tensor: torch.Tensor) -> GradCamResult:
        self.model.zero_grad(set_to_none=True)
        output = self.model(tensor)
        logit = output.reshape(-1)[0]
        logit.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, tensor.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = heatmap[0, 0]
        maximum = float(heatmap.max())
        if maximum > 0:
            heatmap = heatmap / maximum
        return GradCamResult(
            logit=float(logit.detach().cpu()),
            probability=float(torch.sigmoid(logit).detach().cpu()),
            heatmap=heatmap.detach().cpu().numpy(),
        )

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def attention_metrics(heatmap: np.ndarray, sector_mask: np.ndarray) -> dict[str, float]:
    heatmap = np.clip(np.asarray(heatmap, dtype=float), 0, None)
    mask = np.asarray(sector_mask) > 0
    total = float(heatmap.sum())
    if total <= 0 or not mask.any():
        return {name: float("nan") for name in [
            "sector_attention_fraction", "sector_border_fraction", "central_fraction",
            "top_band_fraction", "bottom_band_fraction", "attention_entropy",
        ]}
    normalized = heatmap / total
    kernel_size = max(3, int(round(min(mask.shape) * 0.06)) | 1)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((kernel_size, kernel_size), np.uint8)) > 0
    border = mask & ~eroded
    height, width = mask.shape
    center = np.zeros_like(mask)
    center[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = True
    top = np.zeros_like(mask)
    top[: max(1, int(height * 0.15))] = True
    bottom = np.zeros_like(mask)
    bottom[int(height * 0.85) :] = True
    positive = normalized[normalized > 0]
    entropy = float(-(positive * np.log(positive)).sum() / np.log(normalized.size))
    sector_mass = float(normalized[mask].sum())
    return {
        "sector_attention_fraction": sector_mass,
        "sector_border_fraction": float(normalized[border].sum() / max(sector_mass, 1e-12)),
        "central_fraction": float(normalized[mask & center].sum() / max(sector_mass, 1e-12)),
        "top_band_fraction": float(normalized[mask & top].sum() / max(sector_mass, 1e-12)),
        "bottom_band_fraction": float(normalized[mask & bottom].sum() / max(sector_mass, 1e-12)),
        "attention_entropy": entropy,
    }


def artifact_variants(image: np.ndarray, sector_mask: np.ndarray, band_fraction: float = 0.12) -> dict[str, np.ndarray]:
    image = np.asarray(image, dtype=np.uint8)
    mask = np.asarray(sector_mask) > 0
    height, width = image.shape
    band_h = max(1, round(height * band_fraction))
    band_w = max(1, round(width * band_fraction))
    variants: dict[str, np.ndarray] = {}

    outside = image.copy()
    outside[~mask] = 255
    variants["outside_white"] = outside
    top = image.copy()
    top[:band_h] = 255
    variants["top_band_white"] = top
    right = image.copy()
    right[:, width - band_w :] = 255
    variants["right_band_white"] = right
    marker = image.copy()
    marker[2 : 2 + band_h, 2 : 2 + band_w] = 255
    variants["corner_marker"] = marker
    center = image.copy()
    center[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = 0
    variants["central_occlusion"] = center
    return variants


def predict_probabilities(model: nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            tensor = image_tensor(images[start : start + batch_size], device)
            probabilities.append(torch.sigmoid(model(tensor).reshape(-1)).cpu().numpy())
    return np.concatenate(probabilities)


def occlusion_map(
    model: nn.Module,
    image: np.ndarray,
    sector_mask: np.ndarray,
    device: torch.device,
    grid: int = 7,
) -> tuple[np.ndarray, float]:
    baseline = float(predict_probabilities(model, image[None], device, 1)[0])
    height, width = image.shape
    variants = []
    cells = []
    for row in range(grid):
        y0, y1 = round(row * height / grid), round((row + 1) * height / grid)
        for column in range(grid):
            x0, x1 = round(column * width / grid), round((column + 1) * width / grid)
            if not np.asarray(sector_mask)[y0:y1, x0:x1].any():
                continue
            variant = image.copy()
            variant[y0:y1, x0:x1] = 0
            variants.append(variant)
            cells.append((y0, y1, x0, x1))
    probabilities = predict_probabilities(model, np.stack(variants), device)
    result = np.zeros_like(image, dtype=np.float32)
    for probability, (y0, y1, x0, x1) in zip(probabilities, cells):
        result[y0:y1, x0:x1] = abs(float(probability) - baseline)
    maximum = float(result.max())
    if maximum > 0:
        result /= maximum
    return result, baseline


def map_agreement(gradcam: np.ndarray, occlusion: np.ndarray, sector_mask: np.ndarray) -> float:
    selected = np.asarray(sector_mask) > 0
    if selected.sum() < 3:
        return float("nan")
    correlation = spearmanr(np.asarray(gradcam)[selected], np.asarray(occlusion)[selected]).statistic
    return float(correlation)
