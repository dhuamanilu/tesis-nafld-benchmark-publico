from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from .deep import create_model


def calibration_slope_intercept(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(probabilities / (1 - probabilities)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, max_iter=3000).fit(logits, labels)
    return {"calibration_intercept": float(model.intercept_[0]), "calibration_slope": float(model.coef_[0, 0])}


def decision_curve(labels: np.ndarray, probabilities: np.ndarray, thresholds: list[float]) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    prevalence = labels.mean()
    rows = []
    for threshold in thresholds:
        decision = probabilities >= threshold
        true_positive = np.sum(decision & (labels == 1))
        false_positive = np.sum(decision & (labels == 0))
        odds = threshold / (1 - threshold)
        rows.append(
            {
                "threshold": threshold,
                "net_benefit_model": true_positive / len(labels) - false_positive / len(labels) * odds,
                "net_benefit_all": prevalence - (1 - prevalence) * odds,
                "net_benefit_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_calibration(
    labels: np.ndarray,
    probabilities: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    frame = pd.DataFrame({"label": labels, "probability": probabilities})
    classes = {label: group.reset_index(drop=True) for label, group in frame.groupby("label")}
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"calibration_intercept": [], "calibration_slope": []}
    for _ in range(replicates):
        sampled = pd.concat(
            [group.iloc[rng.integers(0, len(group), len(group))] for group in classes.values()],
            ignore_index=True,
        )
        values = calibration_slope_intercept(sampled["label"], sampled["probability"])
        for key, value in values.items():
            samples[key].append(value)
    point = calibration_slope_intercept(labels, probabilities)
    return {
        key: {
            "value": point[key],
            "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
        }
        for key, values in samples.items()
    }


def benchmark_architecture(
    architecture: str,
    device: torch.device,
    batch_size: int,
    warmup: int,
    repeats: int,
    image_size: int = 224,
) -> dict[str, Any]:
    model = create_model(architecture, imagenet=False).to(device).eval()
    tensor = torch.randn(batch_size, 3, image_size, image_size, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - started)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    del model, tensor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "architecture": architecture,
        "device": str(device),
        "batch_size": batch_size,
        "parameters": parameters,
        "parameter_size_mb_fp32": parameters * 4 / 1024**2,
        "latency_batch_ms_median": float(np.median(durations) * 1000),
        "latency_image_ms_median": float(np.median(durations) * 1000 / batch_size),
        "throughput_images_second": float(batch_size / np.median(durations)),
        "peak_gpu_memory_mb": peak / 1024**2,
    }
