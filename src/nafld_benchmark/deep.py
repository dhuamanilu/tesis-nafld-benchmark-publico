from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .classical import patient_sample_weights


class UltrasoundDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        metadata: pd.DataFrame,
        indices: np.ndarray,
        training: bool,
    ) -> None:
        self.images = images
        self.metadata = metadata.reset_index(drop=True)
        self.indices = np.asarray(indices)
        self.weights = patient_sample_weights(
            self.metadata.iloc[self.indices].reset_index(drop=True)
        ).astype(np.float32)
        augmentations = []
        if training:
            augmentations = [
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomAffine(5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                transforms.ColorJitter(brightness=0.08, contrast=0.08),
            ]
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Grayscale(num_output_channels=3),
                *augmentations,
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return (
            self.transform(self.images[index]),
            torch.tensor(float(self.metadata.iloc[index]["label"]), dtype=torch.float32),
            torch.tensor(float(self.weights[item]), dtype=torch.float32),
            index,
        )


def create_model(architecture: str, imagenet: bool = True) -> nn.Module:
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if imagenet else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if imagenet else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if imagenet else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    return model


def set_trainable_phase(model: nn.Module, architecture: str, finetune: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if architecture == "resnet18":
        modules = [model.fc]
        if finetune:
            modules.append(model.layer4)
    else:
        modules = [model.classifier]
        if finetune:
            modules.extend(list(model.features)[-2:])
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainingResult:
    model: nn.Module
    history: pd.DataFrame
    best_epoch: int


def train_model(
    architecture: str,
    images: np.ndarray,
    metadata: pd.DataFrame,
    train_indices: np.ndarray,
    validation_indices: np.ndarray | None,
    batch_size: int,
    head_epochs: int,
    finetune_epochs: int,
    patience: int,
    seed: int,
    fixed_epochs: int | None = None,
    encoder_checkpoint: str | Path | None = None,
    head_lr: float = 1e-3,
    finetune_lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> TrainingResult:
    if not np.isfinite([head_lr, finetune_lr, weight_decay]).all():
        raise ValueError("Optimizer settings must be finite")
    if head_lr <= 0 or finetune_lr <= 0 or weight_decay < 0:
        raise ValueError("Invalid learning rate or weight decay")
    if head_epochs < 1 or finetune_epochs < 0 or patience < 1 or batch_size < 1:
        raise ValueError("Invalid training budget")
    if fixed_epochs is not None and fixed_epochs < 1:
        raise ValueError("fixed_epochs must be positive")
    if len(train_indices) == 0:
        raise ValueError("Training indices are empty")
    if validation_indices is not None and len(validation_indices) == 0:
        raise ValueError("Validation indices are empty")
    if validation_indices is not None:
        training_patients = set(metadata.iloc[train_indices]["patient_id"])
        validation_patients = set(metadata.iloc[validation_indices]["patient_id"])
        if training_patients & validation_patients:
            raise ValueError("A patient appears in training and validation")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(architecture).to(device)
    if encoder_checkpoint is not None:
        state = torch.load(encoder_checkpoint, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        if unexpected:
            raise ValueError(f"Unexpected encoder checkpoint keys: {unexpected}")
    train_loader = DataLoader(
        UltrasoundDataset(images, metadata, train_indices, training=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    total_epochs = fixed_epochs or head_epochs + finetune_epochs
    validation_loader = None
    if validation_indices is not None:
        validation_loader = DataLoader(
            UltrasoundDataset(images, metadata, validation_indices, training=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_score = -np.inf
    best_epoch = total_epochs - 1
    best_state = None
    stale = 0
    optimizer = None

    for epoch in range(total_epochs):
        finetune = epoch >= head_epochs
        if optimizer is None or epoch == head_epochs:
            set_trainable_phase(model, architecture, finetune)
            optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=finetune_lr if finetune else head_lr,
                weight_decay=weight_decay,
            )
        model.train()
        losses = []
        for batch_images, labels, weights, _ in train_loader:
            batch_images = batch_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(batch_images).squeeze(1)
                loss = (loss_function(logits, labels) * weights).sum() / weights.sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        validation_auc = float("nan")
        if validation_loader is not None:
            validation = predict_logits(model, validation_loader, device)
            patient = (
                validation.groupby("patient_id", as_index=False)
                .agg(label=("label", "first"), logit=("logit", "mean"))
            )
            validation_auc = roc_auc_score(patient["label"], patient["logit"])
            if validation_auc > best_score + 1e-5:
                best_score = validation_auc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": np.mean(losses),
                "validation_patient_auroc": validation_auc,
                "phase": "finetune" if finetune else "head",
                "learning_rate": optimizer.param_groups[0]["lr"],
                "weight_decay": optimizer.param_groups[0]["weight_decay"],
            }
        )
        if validation_loader is not None and epoch >= head_epochs and stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainingResult(model=model, history=pd.DataFrame(history), best_epoch=best_epoch)


def predict_logits(model: nn.Module, loader: DataLoader, device=None) -> pd.DataFrame:
    device = device or next(model.parameters()).device
    model.eval()
    rows = []
    metadata = loader.dataset.metadata
    with torch.no_grad():
        for images, labels, _, indices in loader:
            logits = model(images.to(device, non_blocking=True)).squeeze(1).cpu().numpy()
            for index, label, logit in zip(indices.numpy(), labels.numpy(), logits):
                row = metadata.iloc[int(index)]
                rows.append(
                    {
                        "sample_id": row.sample_id,
                        "patient_id": row.patient_id,
                        "label": int(label),
                        "logit": float(logit),
                    }
                )
    return pd.DataFrame(rows)


def prediction_loader(
    images: np.ndarray, metadata: pd.DataFrame, indices: np.ndarray, batch_size: int
) -> DataLoader:
    return DataLoader(
        UltrasoundDataset(images, metadata, indices, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
