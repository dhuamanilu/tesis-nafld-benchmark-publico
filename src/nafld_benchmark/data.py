from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat


@dataclass(frozen=True)
class ByraSample:
    sample_id: str
    patient_id: str
    image_index: int
    label: int
    fat_percent: float
    image: np.ndarray


def load_byra(path: str | Path) -> list[ByraSample]:
    """Load the public Byra MAT while preserving the patient boundary."""
    path = Path(path)
    records = np.atleast_1d(
        loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    )
    samples: list[ByraSample] = []
    for record in records:
        patient_id = f"byra-p{int(record.id):03d}"
        images = np.asarray(record.images)
        if images.ndim == 2:
            images = images[np.newaxis, ...]
        for image_index, image in enumerate(images):
            samples.append(
                ByraSample(
                    sample_id=f"{patient_id}-i{image_index:02d}",
                    patient_id=patient_id,
                    image_index=image_index,
                    label=int(getattr(record, "class")),
                    fat_percent=float(record.fat),
                    image=np.asarray(image, dtype=np.uint8),
                )
            )
    _validate_byra(samples)
    return samples


def _validate_byra(samples: Iterable[ByraSample]) -> None:
    samples = list(samples)
    if len(samples) != 550:
        raise ValueError(f"Expected 550 Byra images, found {len(samples)}")
    patients = {sample.patient_id for sample in samples}
    if len(patients) != 55:
        raise ValueError(f"Expected 55 Byra patients, found {len(patients)}")
    labels: dict[str, set[int]] = {}
    for sample in samples:
        labels.setdefault(sample.patient_id, set()).add(sample.label)
    inconsistent = [patient for patient, values in labels.items() if len(values) != 1]
    if inconsistent:
        raise ValueError(f"Patients with inconsistent labels: {inconsistent}")


def preprocess_byra_sector(
    image: np.ndarray, image_size: int = 224
) -> tuple[np.ndarray, np.ndarray]:
    """Remove UI and return a normalized square sector plus its binary mask."""
    if image.ndim != 2:
        raise ValueError(f"Expected a grayscale image, got shape {image.shape}")

    height, width = image.shape
    # Byra places ECG/text below the sector and the gray scale at the far right.
    work = image[: int(height * 0.86), : int(width * 0.94)].copy()
    foreground = (work > 4).astype(np.uint8)
    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    connected = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected, 8)
    if count <= 1:
        raise ValueError("No ultrasound sector found")

    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = np.column_stack(np.where(labels == component))[:, ::-1]
    hull = cv2.convexHull(points.astype(np.int32))
    mask = np.zeros_like(work, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    # Keep a conservative interior margin so depth ticks and the orientation
    # marker touching the fan boundary cannot become model features.
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8), iterations=1)
    mask[: max(8, int(mask.shape[0] * 0.04)), :] = 0

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Ultrasound sector mask is empty")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = work[y0:y1, x0:x1]
    cropped_mask = mask[y0:y1, x0:x1]

    normalized = _robust_normalize(cropped, cropped_mask)
    square_image, square_mask = _letterbox(normalized, cropped_mask, image_size)
    return square_image, square_mask


def preprocess_byra_paper_minimal(
    image: np.ndarray, image_size: int = 299
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate the minimally processed full-frame input described by Byra.

    The paper reports removal of non-anatomical frame data followed by bicubic
    resizing to the network input. Its exact crop coordinates and source code
    were not published, so this fixed crop removes the ECG/text strip and gray
    bar while retaining the fan, depth ticks, and native intensities.
    """
    if image.ndim != 2:
        raise ValueError(f"Expected a grayscale image, got shape {image.shape}")
    height, width = image.shape
    cropped = image[: int(height * 0.86), : int(width * 0.94)]
    resized = cv2.resize(
        cropped, (image_size, image_size), interpolation=cv2.INTER_CUBIC
    )
    mask = (resized > 0).astype(np.uint8)
    return resized.astype(np.uint8), mask


def _robust_normalize(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    pixels = image[mask > 0].astype(np.float32)
    low, high = np.percentile(pixels, [1.0, 99.0])
    if high <= low:
        high = low + 1.0
    normalized = np.clip((image.astype(np.float32) - low) / (high - low), 0, 1)
    normalized *= mask
    return np.round(normalized * 255).astype(np.uint8)


def _letterbox(
    image: np.ndarray, mask: np.ndarray, target: int
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape
    scale = min(target / height, target / width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), cv2.INTER_AREA)
    resized_mask = cv2.resize(
        mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
    )
    canvas = np.zeros((target, target), dtype=np.uint8)
    canvas_mask = np.zeros((target, target), dtype=np.uint8)
    x0 = (target - resized_width) // 2
    y0 = (target - resized_height) // 2
    canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    canvas_mask[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized_mask
    canvas *= canvas_mask
    return canvas, canvas_mask


def sample_manifest(samples: Iterable[ByraSample]) -> pd.DataFrame:
    rows = []
    for sample in samples:
        rows.append(
            {
                "sample_id": sample.sample_id,
                "patient_id": sample.patient_id,
                "image_index": sample.image_index,
                "label": sample.label,
                "fat_percent": sample.fat_percent,
                "pixel_sha256": sha256(sample.image.tobytes()).hexdigest(),
                "height": sample.image.shape[0],
                "width": sample.image.shape[1],
            }
        )
    manifest = pd.DataFrame(rows).sort_values(["patient_id", "image_index"])
    counts = manifest.groupby("pixel_sha256").size().rename("duplicate_count")
    manifest = manifest.join(counts, on="pixel_sha256")
    manifest["duplicate_group"] = manifest["pixel_sha256"].where(
        manifest["duplicate_count"] > 1, ""
    )
    return manifest.reset_index(drop=True)
