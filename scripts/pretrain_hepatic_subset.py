from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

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
TCIA_ZIP = next((ROOT / "datasets/raw/tcia_bmode_ceus_liver/sample_series").rglob("*.zip"))
CACHE = ROOT / "experiments/cache/hepatic_pretraining"
VIEWS = ["FPH", "GBH", "LHA", "LHP", "LHV", "RH", "SPH"]


class ZipImages(Dataset):
    def __init__(self, zip_path: Path, rows: pd.DataFrame, training: bool):
        self.zip_path = zip_path
        self.rows = rows.reset_index(drop=True)
        ops = [transforms.Resize((224, 224))]
        if training:
            ops += [transforms.RandomHorizontalFlip(), transforms.RandomAffine(5, translate=(0.03, 0.03))]
        ops += [
            transforms.Grayscale(3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with ZipFile(self.zip_path) as archive:
            image = Image.open(io.BytesIO(archive.read(row.path))).convert("L")
        return self.transform(image), int(row.label)


def lus_subset(seed: int = 20260619) -> pd.DataFrame:
    with ZipFile(LUS_ZIP) as archive:
        jpgs = [name for name in archive.namelist() if name.lower().endswith(".jpg")]
    rows = []
    for name in jpgs:
        parts = name.split("/")
        if len(parts) >= 3 and parts[1] in VIEWS:
            rows.append({"patient_id": parts[0], "view": parts[1], "path": name})
    frame = pd.DataFrame(rows).sort_values("path").drop_duplicates(["patient_id", "view"])
    patients = frame["patient_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    selected = rng.choice(patients, size=min(210, len(patients)), replace=False)
    frame = frame[frame["patient_id"].isin(selected)].copy()
    rng.shuffle(selected)
    validation = set(selected[:42])
    frame["split"] = np.where(frame["patient_id"].isin(validation), "validation", "train")
    frame["label"] = frame["view"].map({view: index for index, view in enumerate(VIEWS)})
    return frame.reset_index(drop=True)


def tcia_frames(limit: int = 30) -> list[Image.Image]:
    frames = []
    with ZipFile(TCIA_ZIP) as archive:
        for name in [item for item in archive.namelist() if item.endswith(".dcm")]:
            dataset = pydicom.dcmread(io.BytesIO(archive.read(name)))
            array = dataset.pixel_array
            choices = np.linspace(0, len(array) - 1, 10, dtype=int)
            for index in choices:
                # Left panel is B-mode; right panel is CEUS.
                gray = np.asarray(Image.fromarray(array[index]).convert("L"))[:, :585]
                frames.append(Image.fromarray(gray))
    return frames[:limit]


def evaluate(model, loader, device):
    model.eval()
    labels, predictions = [], []
    with torch.no_grad():
        for images, target in loader:
            prediction = model(images.to(device)).argmax(1).cpu().numpy()
            labels.extend(target.numpy())
            predictions.extend(prediction)
    return balanced_accuracy_score(labels, predictions)


def encoder_state(model):
    return {key: value.cpu() for key, value in model.state_dict().items() if not key.startswith("fc.")}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    started = time.perf_counter()
    experiment_id = next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / "experiments/results" / experiment_id
    figures = output / "figures"
    figures.mkdir(parents=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    subset = lus_subset()
    train = subset[subset.split == "train"]
    validation = subset[subset.split == "validation"]
    train_loader = DataLoader(ZipImages(LUS_ZIP, train, True), batch_size=32, shuffle=True, num_workers=0)
    validation_loader = DataLoader(ZipImages(LUS_ZIP, validation, False), batch_size=32, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(VIEWS))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(3):
        model.train()
        losses = []
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "loss": np.mean(losses), "balanced_accuracy": evaluate(model, validation_loader, device)})

    lus_checkpoint = CACHE / "resnet18_lus_views_encoder.pt"
    torch.save(encoder_state(model), lus_checkpoint)
    frames = tcia_frames()
    adaptation = transforms.Compose([
        transforms.Resize((224, 224)), transforms.Grayscale(3), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    # Unsupervised AdaBN smoke adaptation; one TCIA patient cannot establish benefit.
    model.train()
    with torch.no_grad():
        for start in range(0, len(frames), 10):
            batch = torch.stack([adaptation(image) for image in frames[start:start + 10]]).to(device)
            model(batch)
    adapted_checkpoint = CACHE / "resnet18_lus_tcia_adabn_encoder.pt"
    torch.save(encoder_state(model), adapted_checkpoint)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output / "training_history.csv", index=False, lineterminator="\n")
    subset.to_csv(output / "subset_manifest.csv", index=False, lineterminator="\n")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(history_frame.epoch + 1, history_frame.balanced_accuracy, marker="o")
    ax.set(xlabel="Epoca", ylabel="Balanced accuracy", title="Preentrenamiento LUS-7Seg: clasificacion de vistas", ylim=(0, 1))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "lus_view_pretraining.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for axis, image in zip(axes.ravel(), frames[:10]):
        axis.imshow(image, cmap="gray")
        axis.axis("off")
    fig.suptitle("Subconjunto TCIA B-mode usado para AdaBN")
    fig.tight_layout()
    fig.savefig(figures / "tcia_bmode_subset.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "lus_subjects": int(subset.patient_id.nunique()),
        "lus_images": int(len(subset)),
        "lus_validation_balanced_accuracy": float(history_frame.iloc[-1].balanced_accuracy),
        "tcia_patients": 1,
        "tcia_frames": len(frames),
        "lus_checkpoint_sha256": file_sha256(lus_checkpoint),
        "adapted_checkpoint_sha256": file_sha256(adapted_checkpoint),
    }
    write_json(output / "metrics.json", metrics)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    commit, _ = git_revision()
    (output / "summary.md").write_text(
        f"""# {experiment_id}: preentrenamiento hepatico piloto

- LUS-7Seg: {metrics['lus_subjects']} sujetos, {metrics['lus_images']} imagenes, split estricto por sujeto.
- Tarea LUS: siete vistas; balanced accuracy final {metrics['lus_validation_balanced_accuracy']:.3f}.
- TCIA: 30 frames B-mode de un solo paciente, usados solo para AdaBN no supervisado.
- Checkpoint LUS SHA-256: `{metrics['lus_checkpoint_sha256']}`.
- Checkpoint LUS+TCIA SHA-256: `{metrics['adapted_checkpoint_sha256']}`.
- Commit: `{commit}`.

TCIA no permite estimar generalizacion. El siguiente experimento debe comparar
estos pesos contra ImageNet en los mismos folds Byra.
""",
        encoding="utf-8",
    )
    append_registry(ROOT / "experiments/registry.csv", {
        "experiment_id": experiment_id, "date": pd.Timestamp.today().date().isoformat(),
        "status": "completed", "family": "hepatic_pretraining_pilot", "dataset": "lus_7seg+tcia",
        "config": "scripts/pretrain_hepatic_subset.py", "git_commit": commit[:12], "split_hash": "subject_strict_seed_20260619",
        "primary_metric": "lus_balanced_accuracy", "primary_value": metrics["lus_validation_balanced_accuracy"],
        "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"), "notes": "210 LUS subjects; 1 TCIA patient; checkpoints stored in ignored cache",
    })
    append_markdown_log(ROOT / "experiments/EXPERIMENT_LOG.md", f"""## {experiment_id} - preentrenamiento hepatico piloto

- Estado: `completed`
- LUS: {metrics['lus_subjects']} sujetos/{metrics['lus_images']} imagenes; balanced accuracy {metrics['lus_validation_balanced_accuracy']:.3f}.
- TCIA: 30 frames de un paciente para AdaBN; no es validacion.
- Artefactos: `experiments/results/{experiment_id}/`
""")
    print(f"experiment_id={experiment_id}")
    print(f"lus_balanced_accuracy={metrics['lus_validation_balanced_accuracy']:.6f}")


if __name__ == "__main__":
    main()
