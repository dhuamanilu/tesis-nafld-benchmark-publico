from __future__ import annotations

import argparse
import copy
import io
import random
import time
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import torch
import yaml
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from nafld_benchmark.external import file_sha256
from nafld_benchmark.pretraining import (
    LUS_VIEWS,
    build_full_lus_manifest,
    lus_subject_split_hash,
)
from nafld_benchmark.tracking import (
    append_markdown_log,
    append_registry,
    environment_snapshot,
    git_revision,
    next_experiment_id,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
LUS_ZIP = ROOT / "datasets/raw/lus_7seg/LUS-7Seg_Data.zip"
TCIA_ROOT = ROOT / "datasets/raw/tcia_bmode_ceus_liver/sample_series"
CACHE = ROOT / "experiments/cache/hepatic_pretraining"


class ZipImages(Dataset):
    def __init__(self, zip_path: Path, rows: pd.DataFrame, training: bool):
        self.zip_path = zip_path
        self.rows = rows.reset_index(drop=True)
        self.archive: ZipFile | None = None
        operations = [transforms.Resize((224, 224))]
        if training:
            operations += [
                transforms.RandomHorizontalFlip(),
                transforms.RandomAffine(5, translate=(0.03, 0.03)),
            ]
        operations += [
            transforms.Grayscale(3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        if self.archive is None:
            self.archive = ZipFile(self.zip_path)
        row = self.rows.iloc[index]
        image = Image.open(io.BytesIO(self.archive.read(row.path))).convert("L")
        return self.transform(image), int(row.label), index


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels, predictions, indices = [], [], []
    with torch.inference_mode():
        for images, target, row_indices in loader:
            output = model(images.to(device, non_blocking=True)).argmax(1).cpu()
            labels.extend(target.numpy())
            predictions.extend(output.numpy())
            indices.extend(row_indices.numpy())
    return np.asarray(labels), np.asarray(predictions), np.asarray(indices)


def encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if not key.startswith("fc.")
    }


def tcia_frames(limit: int = 30) -> list[Image.Image]:
    zip_path = next(TCIA_ROOT.rglob("*.zip"))
    frames = []
    with ZipFile(zip_path) as archive:
        dicoms = [name for name in archive.namelist() if name.endswith(".dcm")]
        for name in dicoms:
            dataset = pydicom.dcmread(io.BytesIO(archive.read(name)))
            array = dataset.pixel_array
            for index in np.linspace(0, len(array) - 1, 10, dtype=int):
                gray = np.asarray(Image.fromarray(array[index]).convert("L"))[:, :585]
                frames.append(Image.fromarray(gray))
    return frames[:limit]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260619)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    set_seed(args.seed)
    experiment_id = args.experiment_id or next_experiment_id(
        ROOT / "experiments/registry.csv"
    )
    output = ROOT / "experiments/results" / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    manifest = build_full_lus_manifest(
        LUS_ZIP, args.seed, args.validation_fraction
    )
    train = manifest[manifest.split == "train"]
    validation = manifest[manifest.split == "validation"]
    train_loader = DataLoader(
        ZipImages(LUS_ZIP, train, True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    validation_dataset = ZipImages(LUS_ZIP, validation, False)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(LUS_VIEWS))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_score = -1.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for images, labels, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = loss_function(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        labels, predictions, _ = predict(model, validation_loader, device)
        balanced = float(balanced_accuracy_score(labels, predictions))
        macro_f1 = float(f1_score(labels, predictions, average="macro"))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation_balanced_accuracy": balanced,
                "validation_macro_f1": macro_f1,
            }
        )
        if balanced > best_score:
            best_score = balanced
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.6f} "
            f"balanced_accuracy={balanced:.6f}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("No LUS checkpoint was selected")
    model.load_state_dict(best_state)
    labels, predictions, indices = predict(model, validation_loader, device)
    prediction_frame = validation_dataset.rows.iloc[indices][
        ["sample_id", "patient_id", "view", "label", "path"]
    ].copy()
    prediction_frame["prediction"] = predictions
    prediction_frame["prediction_view"] = [LUS_VIEWS[index] for index in predictions]

    full_checkpoint = CACHE / "resnet18_lus_full_views_encoder.pt"
    torch.save(encoder_state(model), full_checkpoint)
    frames = tcia_frames()
    adaptation = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.Grayscale(3),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            ),
        ]
    )
    model.train()
    with torch.no_grad():
        for start in range(0, len(frames), 10):
            batch = torch.stack(
                [adaptation(image) for image in frames[start : start + 10]]
            ).to(device)
            model(batch)
    adapted_checkpoint = CACHE / "resnet18_lus_full_tcia_adabn_encoder.pt"
    torch.save(encoder_state(model), adapted_checkpoint)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(
        output / "training_history.csv", index=False, lineterminator="\n"
    )
    manifest.to_csv(output / "data_manifest.csv", index=False, lineterminator="\n")
    prediction_frame.to_csv(
        output / "validation_predictions.csv", index=False, lineterminator="\n"
    )
    config = {
        "experiment_id": experiment_id,
        "seed": args.seed,
        "dataset": "LUS-7Seg complete",
        "images": int(len(manifest)),
        "subjects": int(manifest.patient_id.nunique()),
        "validation_fraction": args.validation_fraction,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "architecture": "torchvision resnet18 ImageNet",
        "task": "seven_view_classification",
        "optimizer": "AdamW(lr=2e-4, weight_decay=1e-4)",
        "augmentations": "horizontal_flip; affine_5deg_translate_0.03",
        "selection": "best validation balanced accuracy",
    }
    (output / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(history_frame.epoch + 1, history_frame.train_loss, marker="o")
    axes[0].set(xlabel="Epoca", ylabel="Perdida", title="Entrenamiento LUS completo")
    axes[1].plot(
        history_frame.epoch + 1,
        history_frame.validation_balanced_accuracy,
        marker="o",
        label="Balanced accuracy",
    )
    axes[1].plot(
        history_frame.epoch + 1,
        history_frame.validation_macro_f1,
        marker="s",
        label="Macro-F1",
    )
    axes[1].set(xlabel="Epoca", ylabel="Metrica", ylim=(0, 1), title="Validacion por sujeto")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(figures / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        labels=np.arange(len(LUS_VIEWS)),
        display_labels=LUS_VIEWS,
        normalize="true",
        cmap="Blues",
        ax=axis,
        colorbar=False,
    )
    axis.set_title("LUS completo: confusion normalizada por vista")
    figure.tight_layout()
    figure.savefig(figures / "validation_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    metrics = {
        "lus_subjects": int(manifest.patient_id.nunique()),
        "lus_images": int(len(manifest)),
        "train_subjects": int(train.patient_id.nunique()),
        "train_images": int(len(train)),
        "validation_subjects": int(validation.patient_id.nunique()),
        "validation_images": int(len(validation)),
        "best_epoch": int(history_frame.validation_balanced_accuracy.idxmax() + 1),
        "validation_balanced_accuracy": best_score,
        "validation_macro_f1": float(f1_score(labels, predictions, average="macro")),
        "tcia_patients": 1,
        "tcia_frames": len(frames),
        "dataset_sha256": file_sha256(LUS_ZIP),
        "split_sha256": lus_subject_split_hash(manifest),
        "full_checkpoint_sha256": file_sha256(full_checkpoint),
        "adapted_checkpoint_sha256": file_sha256(adapted_checkpoint),
    }
    write_json(output / "metrics.json", metrics)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    commit, _ = git_revision()
    summary = f"""# {experiment_id}: preentrenamiento LUS-7Seg completo

- LUS-7Seg: {metrics['lus_subjects']} sujetos, {metrics['lus_images']} imagenes.
- Train: {metrics['train_subjects']} sujetos/{metrics['train_images']} imagenes.
- Validacion: {metrics['validation_subjects']} sujetos/{metrics['validation_images']} imagenes.
- Tarea: siete vistas; balanced accuracy {metrics['validation_balanced_accuracy']:.3f}.
- Macro-F1: {metrics['validation_macro_f1']:.3f}; mejor epoca {metrics['best_epoch']}.
- TCIA: 30 frames B-mode de un paciente, solo para checkpoint AdaBN separado.
- Checkpoint LUS completo SHA-256: `{metrics['full_checkpoint_sha256']}`.
- Checkpoint LUS completo+TCIA SHA-256: `{metrics['adapted_checkpoint_sha256']}`.
- Split por sujeto SHA-256: `{metrics['split_sha256']}`.
- Commit: `{commit}`.

Ninguna etiqueta LUS o TCIA se interpreta como esteatosis. El valor clinico se
evalua despues sobre Byra con biopsia y los mismos folds del benchmark.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "hepatic_pretraining_lus_full",
            "dataset": "lus_7seg+tcia",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": metrics["split_sha256"],
            "primary_metric": "lus_balanced_accuracy",
            "primary_value": metrics["validation_balanced_accuracy"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"2415 LUS subjects; 10507 images; 1 TCIA patient; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - preentrenamiento LUS-7Seg completo

- Estado: `completed`
- LUS: {metrics['lus_subjects']} sujetos/{metrics['lus_images']} imagenes.
- Validacion por sujeto: balanced accuracy {metrics['validation_balanced_accuracy']:.3f}; macro-F1 {metrics['validation_macro_f1']:.3f}.
- Checkpoints LUS y LUS+TCIA guardados en cache con hashes en `metrics.json`.
- Duracion: {environment['runtime_seconds']:.1f} segundos en {environment['cuda_device'] or 'CPU'}.
- Artefactos: `experiments/results/{experiment_id}/`
""",
    )
    print(f"experiment_id={experiment_id}")
    print(f"validation_balanced_accuracy={best_score:.6f}")
    print(f"full_checkpoint={full_checkpoint}")
    print(f"adapted_checkpoint={adapted_checkpoint}")


if __name__ == "__main__":
    main()
