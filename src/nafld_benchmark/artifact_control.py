from __future__ import annotations

import cv2
import numpy as np


def mask_geometry_features(mask: np.ndarray, profile_bins: int = 16) -> tuple[np.ndarray, list[str]]:
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    height, width = mask.shape
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Sector mask is empty")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    base = [
        mask.mean(), xs.mean() / width, ys.mean() / height,
        (x1 - x0) / width, (y1 - y0) / height,
        perimeter / (2 * (height + width)),
    ]
    row_profile = cv2.resize(mask.mean(axis=1).reshape(-1, 1), (1, profile_bins), interpolation=cv2.INTER_AREA).ravel()
    column_profile = cv2.resize(mask.mean(axis=0).reshape(1, -1), (profile_bins, 1), interpolation=cv2.INTER_AREA).ravel()
    names = ["area_fraction", "centroid_x", "centroid_y", "bbox_width", "bbox_height", "perimeter_normalized"]
    names += [f"row_profile_{index:02d}" for index in range(profile_bins)]
    names += [f"column_profile_{index:02d}" for index in range(profile_bins)]
    return np.asarray([*base, *row_profile, *column_profile], dtype=np.float32), names


def mask_downsample_features(mask: np.ndarray, size: int = 14) -> tuple[np.ndarray, list[str]]:
    reduced = cv2.resize((np.asarray(mask) > 0).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    names = [f"mask_{row:02d}_{column:02d}" for row in range(size) for column in range(size)]
    return reduced.ravel(), names


def artifact_feature_sets(masks: np.ndarray) -> dict[str, tuple[np.ndarray, list[str]]]:
    geometry_rows = [mask_geometry_features(mask) for mask in masks]
    downsample_rows = [mask_downsample_features(mask) for mask in masks]
    geometry = np.stack([row[0] for row in geometry_rows])
    downsample = np.stack([row[0] for row in downsample_rows])
    geometry_names = geometry_rows[0][1]
    downsample_names = downsample_rows[0][1]
    return {
        "mask_geometry": (geometry, geometry_names),
        "mask_downsample": (downsample, downsample_names),
        "mask_combined": (np.concatenate([geometry, downsample], axis=1), [*geometry_names, *downsample_names]),
    }
