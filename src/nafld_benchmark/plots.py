from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)


def save_evaluation_figures(predictions: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = predictions["label"].to_numpy()
    probabilities = predictions["probability"].to_numpy()
    decisions = predictions["prediction"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    RocCurveDisplay.from_predictions(labels, probabilities, ax=axes[0], name="Benchmark")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="0.6")
    axes[0].set_title("ROC a nivel paciente")
    PrecisionRecallDisplay.from_predictions(
        labels, probabilities, ax=axes[1], name="Benchmark"
    )
    axes[1].set_title("Precision-recall a nivel paciente")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_pr_patient.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    observed, predicted = calibration_curve(
        labels, probabilities, n_bins=6, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.6", label="Perfecta")
    ax.plot(predicted, observed, marker="o", label="Modelo")
    ax.set(xlabel="Probabilidad predicha", ylabel="Frecuencia observada")
    ax.set_title("Calibracion a nivel paciente")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_patient.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    matrix = confusion_matrix(labels, decisions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(matrix, display_labels=["Normal", "Esteatosis"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Matriz de confusion por paciente")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_patient.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_preprocessing_contact_sheet(
    images: list[np.ndarray], labels: list[str], path: str | Path, columns: int = 4
) -> None:
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 2.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, image, label in zip(axes, images, labels):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(label, fontsize=9)
        axis.axis("off")
    for axis in axes[len(images) :]:
        axis.axis("off")
    fig.suptitle("Control visual del preprocesamiento Byra", fontsize=13)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
