from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, laplace, sobel


INDICATORS = ["entropy_bits", "intensity_iqr", "gradient_energy", "laplacian_energy",
              "low_fraction", "high_fraction", "sector_occupancy"]


def describe_image(image: np.ndarray, mask: np.ndarray) -> dict:
    if image.dtype != np.uint8 or image.ndim != 2 or image.shape != mask.shape:
        raise ValueError("Expected an aligned uint8 grayscale image and sector mask")
    sector = mask.astype(bool)
    interior = binary_erosion(sector, structure=np.ones((3, 3), dtype=bool), iterations=2)
    values = image[interior]
    result = {"sector_occupancy": float(sector.mean()), "interior_pixels": int(interior.sum())}
    if not len(values):
        return {**dict.fromkeys(INDICATORS[:-1], np.nan), **result}
    histogram = np.bincount(values, minlength=256)
    mass = histogram[histogram > 0] / len(values)
    normalized = image.astype(np.float64) / 255.0
    gx, gy = [sobel(normalized, axis=axis)[interior] / 8.0 for axis in (0, 1)]
    q25, q75 = np.percentile(values, [25, 75])
    return {**result, "entropy_bits": float(-np.sum(mass * np.log2(mass))),
            "intensity_iqr": float(q75 - q25), "gradient_energy": float(np.mean(gx**2 + gy**2)),
            "laplacian_energy": float(np.mean(laplace(normalized)[interior]**2)),
            "low_fraction": float(np.mean(values <= 5)), "high_fraction": float(np.mean(values >= 250))}


def summarize_patients(images: pd.DataFrame) -> pd.DataFrame:
    grouped = images.groupby("patient_id", sort=True)
    result = grouped.agg(n_images=("sample_id", "size"))
    for indicator in INDICATORS:
        result[indicator] = grouped[indicator].median()
        result[f"{indicator}_image_iqr"] = grouped[indicator].quantile(.75) - grouped[indicator].quantile(.25)
    return result.reset_index()


def error_groups(predictions: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    joined = predictions.merge(patients, on="patient_id", validate="one_to_one", how="left", indicator=True)
    if not joined["_merge"].eq("both").all() or len(joined) != len(patients):
        raise ValueError("Quality and OOF predictions have different patient sets")
    group = np.select([(joined.label == 0) & (joined.prediction == 1),
                       (joined.label == 0) & (joined.prediction == 0),
                       (joined.label == 1) & (joined.prediction == 0)], ["FP", "TN", "FN"], default="TP")
    return joined.drop(columns="_merge").assign(error_group=group)
