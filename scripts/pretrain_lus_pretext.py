from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader

from nafld_benchmark.external import file_sha256
from nafld_benchmark.lus_pretext import (
    CachedLUSPretextDataset,
    MoCoResNet18,
    MultitaskMoCoResNet18,
    ResNet18Segmenter,
    binary_segmentation_scores,
    build_lus_annotation_manifest,
    crop_to_roi,
    decode_lus_sample,
    export_resnet18_encoder,
    ensure_lus_roi_cache,
    representation_features,
    segmentation_loss,
)
from nafld_benchmark.pretraining import LUS_VIEWS, lus_subject_split_hash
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
CACHE = ROOT / "experiments/cache/hepatic_pretraining"
ROI_CACHE = ROOT / "experiments/cache/lus_roi_224"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["ssl", "segmentation", "multitask"], required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260619)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_model(task: str, queue_size: int) -> nn.Module:
    if task == "ssl":
        return MoCoResNet18(queue_size=queue_size)
    if task == "segmentation":
        return ResNet18Segmenter()
    return MultitaskMoCoResNet18(queue_size=queue_size)


def loader_options(workers: int, device: torch.device) -> dict:
    options = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers:
        options.update({"persistent_workers": True, "prefetch_factor": 2})
    return options


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    losses = []
    contrastive_losses = []
    segmentation_losses = []
    contrastive_correct = 0
    contrastive_total = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            if task == "ssl":
                first, second, _ = batch
                logits, labels = model(
                    first.to(device, non_blocking=True),
                    second.to(device, non_blocking=True),
                )
                contrastive = nn.functional.cross_entropy(logits, labels)
                loss = contrastive
            elif task == "segmentation":
                images, masks, _ = batch
                logits = model(images.to(device, non_blocking=True))
                segment = segmentation_loss(logits, masks.to(device, non_blocking=True))
                loss = segment
            else:
                first, second, masks, valid, _ = batch
                logits, labels, segmentation = model(
                    first.to(device, non_blocking=True),
                    second.to(device, non_blocking=True),
                )
                contrastive = nn.functional.cross_entropy(logits, labels)
                segment = segmentation_loss(
                    segmentation,
                    masks.to(device, non_blocking=True),
                    valid.to(device, non_blocking=True),
                )
                loss = contrastive + segment
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        if task in {"ssl", "multitask"}:
            contrastive_losses.append(float(contrastive.detach().cpu()))
            contrastive_correct += int((logits.argmax(1) == labels).sum().detach().cpu())
            contrastive_total += len(labels)
        if task in {"segmentation", "multitask"}:
            segmentation_losses.append(float(segment.detach().cpu()))
    return {
        "train_loss": float(np.mean(losses)),
        "train_contrastive_loss": float(np.mean(contrastive_losses))
        if contrastive_losses
        else float("nan"),
        "train_segmentation_loss": float(np.mean(segmentation_losses))
        if segmentation_losses
        else float("nan"),
        "train_contrastive_top1": contrastive_correct / max(1, contrastive_total),
    }


def validate(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses = []
    contrastive_losses = []
    segmentation_losses = []
    dices = []
    ious = []
    correct = 0
    total = 0
    with torch.inference_mode():
        for batch in loader:
            if task == "ssl":
                first, second, _ = batch
                logits, labels = model(
                    first.to(device, non_blocking=True),
                    second.to(device, non_blocking=True),
                    update_queue=False,
                )
                contrastive = nn.functional.cross_entropy(logits, labels)
                loss = contrastive
            elif task == "segmentation":
                images, masks, _ = batch
                masks = masks.to(device, non_blocking=True)
                segmentation = model(images.to(device, non_blocking=True))
                segment = segmentation_loss(segmentation, masks)
                dice, iou = binary_segmentation_scores(segmentation, masks)
                dices.extend(dice.cpu().tolist())
                ious.extend(iou.cpu().tolist())
                loss = segment
            else:
                first, second, masks, valid, _ = batch
                masks = masks.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                logits, labels, segmentation = model(
                    first.to(device, non_blocking=True),
                    second.to(device, non_blocking=True),
                    update_queue=False,
                )
                contrastive = nn.functional.cross_entropy(logits, labels)
                segment = segmentation_loss(segmentation, masks, valid)
                valid_rows = valid > 0.5
                if valid_rows.any():
                    dice, iou = binary_segmentation_scores(
                        segmentation[valid_rows], masks[valid_rows]
                    )
                    dices.extend(dice.cpu().tolist())
                    ious.extend(iou.cpu().tolist())
                loss = contrastive + segment
            losses.append(float(loss.detach().cpu()))
            if task in {"ssl", "multitask"}:
                contrastive_losses.append(float(contrastive.detach().cpu()))
                correct += int((logits.argmax(1) == labels).sum().cpu())
                total += len(labels)
            if task in {"segmentation", "multitask"}:
                segmentation_losses.append(float(segment.detach().cpu()))
    return {
        "validation_loss": float(np.mean(losses)),
        "validation_contrastive_loss": float(np.mean(contrastive_losses))
        if contrastive_losses
        else float("nan"),
        "validation_segmentation_loss": float(np.mean(segmentation_losses))
        if segmentation_losses
        else float("nan"),
        "validation_contrastive_top1": correct / max(1, total),
        "validation_dice": float(np.mean(dices)) if dices else float("nan"),
        "validation_iou": float(np.mean(ious)) if ious else float("nan"),
    }


def segmentation_predictions(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if task == "segmentation":
                images, masks, indices = batch
                valid = torch.ones(len(indices), dtype=torch.bool)
                logits = model(images.to(device, non_blocking=True))
            else:
                first, second, masks, valid_float, indices = batch
                _, _, logits = model(
                    first.to(device, non_blocking=True),
                    second.to(device, non_blocking=True),
                    update_queue=False,
                )
                valid = valid_float > 0.5
            dice, iou = binary_segmentation_scores(logits.cpu(), masks)
            for index, is_valid, dice_value, iou_value in zip(indices, valid, dice, iou):
                if not bool(is_valid):
                    continue
                source = loader.dataset.rows.iloc[int(index)]
                rows.append(
                    {
                        "sample_id": source["sample_id"],
                        "patient_id": source["patient_id"],
                        "view": source["view"],
                        "path": source["path"],
                        "dice": float(dice_value),
                        "iou": float(iou_value),
                    }
                )
    return pd.DataFrame(rows)


def representation_projection(
    model: nn.Module,
    task: str,
    rows: pd.DataFrame,
    image_size: int,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> pd.DataFrame:
    dataset = CachedLUSPretextDataset(
        ROI_CACHE, rows, "representation", False, image_size
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, **loader_options(workers, device)
    )
    features = []
    indices = []
    model.eval()
    with torch.inference_mode():
        for images, batch_indices in loader:
            value = representation_features(model, task, images.to(device, non_blocking=True))
            features.append(value.cpu().numpy())
            indices.extend(batch_indices.numpy().tolist())
    coordinates = PCA(n_components=2, random_state=20260620).fit_transform(np.concatenate(features))
    result = dataset.rows.iloc[indices][["sample_id", "patient_id", "view", "path"]].copy()
    result["pca_1"] = coordinates[:, 0]
    result["pca_2"] = coordinates[:, 1]
    return result


def save_training_curves(history: pd.DataFrame, task: str, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(history.epoch, history.train_loss, marker="o", label="Train")
    axes[0].plot(history.epoch, history.validation_loss, marker="s", label="Validation")
    axes[0].set(xlabel="Epoca", ylabel="Perdida", title="Objetivo pretexto")
    axes[0].legend()
    if task == "ssl":
        axes[1].plot(history.epoch, history.validation_contrastive_top1, marker="o")
        axes[1].set(ylabel="Top-1 contrastivo", ylim=(0, 1))
    else:
        axes[1].plot(history.epoch, history.validation_dice, marker="o", label="Dice")
        axes[1].plot(history.epoch, history.validation_iou, marker="s", label="IoU")
        axes[1].set(ylabel="Metrica", ylim=(0, 1))
        axes[1].legend()
    axes[1].set(xlabel="Epoca", title="Validacion por sujeto")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle(f"LUS-7Seg completo: {task}")
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_annotation_contact_sheet(rows: pd.DataFrame, path: Path) -> None:
    selected = pd.concat(
        [rows[rows["view"] == view].sort_values("sample_id").head(1) for view in LUS_VIEWS],
        ignore_index=True,
    )
    figure, axes = plt.subplots(len(selected), 3, figsize=(10, 2.2 * len(selected)))
    with ZipFile(LUS_ZIP) as archive:
        for row_index, row in selected.iterrows():
            image, liver, roi = decode_lus_sample(
                archive, row["path"], row["mask_path"]
            )
            cropped, cropped_liver = crop_to_roi(image, roi, liver)
            overlay = np.asarray(cropped.convert("RGB")).copy()
            liver_array = np.asarray(cropped_liver) > 0
            overlay[liver_array, 0] = 255
            overlay[liver_array, 1:] = (overlay[liver_array, 1:] * 0.35).astype(np.uint8)
            axes[row_index, 0].imshow(image, cmap="gray")
            axes[row_index, 1].imshow(cropped, cmap="gray")
            axes[row_index, 2].imshow(overlay)
            axes[row_index, 0].text(
                -0.04,
                0.5,
                row["view"],
                transform=axes[row_index, 0].transAxes,
                ha="right",
                va="center",
                fontweight="bold",
            )
    for axis in axes.flat:
        axis.axis("off")
    axes[0, 0].set_title("Imagen original")
    axes[0, 1].set_title("ROI anotado")
    axes[0, 2].set_title("Mascara hepatica")
    figure.suptitle("Control visual LUS-7Seg por vista")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_pca_figure(projection: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 5.4))
    for view, group in projection.groupby("view"):
        axis.scatter(group.pca_1, group.pca_2, s=10, alpha=0.55, label=view)
    axis.set(xlabel="PCA 1", ylabel="PCA 2", title="Representaciones de validacion LUS")
    axis.legend(ncol=4, fontsize=8)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_segmentation_examples(
    model: nn.Module,
    task: str,
    rows: pd.DataFrame,
    image_size: int,
    device: torch.device,
    path: Path,
) -> None:
    valid = rows[rows.has_liver_mask].copy()
    selected = pd.concat(
        [valid[valid["view"] == view].sort_values("sample_id").head(1) for view in LUS_VIEWS],
        ignore_index=True,
    )
    dataset_task = "segmentation" if task == "segmentation" else "multitask"
    dataset = CachedLUSPretextDataset(
        ROI_CACHE, selected, dataset_task, False, image_size
    )
    figure, axes = plt.subplots(len(selected), 3, figsize=(9, 2.2 * len(selected)))
    model.eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            if task == "segmentation":
                image, truth, _ = dataset[index]
                prediction = model(image.unsqueeze(0).to(device)).cpu()[0, 0]
            else:
                first, second, truth, _, _ = dataset[index]
                _, _, output = model(
                    first.unsqueeze(0).to(device),
                    second.unsqueeze(0).to(device),
                    update_queue=False,
                )
                image = first
                prediction = output.cpu()[0, 0]
            display = image[0] * 0.229 + 0.485
            axes[index, 0].imshow(display, cmap="gray", vmin=0, vmax=1)
            axes[index, 1].imshow(truth[0], cmap="gray", vmin=0, vmax=1)
            axes[index, 2].imshow(torch.sigmoid(prediction), cmap="magma", vmin=0, vmax=1)
            axes[index, 0].text(
                -0.04,
                0.5,
                selected.iloc[index]["view"],
                transform=axes[index, 0].transAxes,
                ha="right",
                va="center",
                fontweight="bold",
            )
    for axis in axes.flat:
        axis.axis("off")
    axes[0, 0].set_title("Entrada ROI")
    axes[0, 1].set_title("Referencia")
    axes[0, 2].set_title("Probabilidad")
    figure.suptitle(f"Segmentacion hepatica: {task}")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    set_seed(args.seed)
    default_batches = {"ssl": 32, "segmentation": 16, "multitask": 8}
    batch_size = args.batch_size or default_batches[args.task]
    start_commit, start_status = git_revision()
    experiment_id = args.experiment_id or next_experiment_id(ROOT / "experiments/registry.csv")
    output = ROOT / "experiments/results" / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    manifest = build_lus_annotation_manifest(
        LUS_ZIP, args.seed, args.validation_fraction
    )
    manifest["cache_index"] = np.arange(len(manifest))
    cache_metadata = ensure_lus_roi_cache(
        LUS_ZIP, manifest, ROI_CACHE, args.image_size
    )
    manifest["training_eligible"] = True
    if args.task == "segmentation":
        manifest["training_eligible"] = manifest.has_liver_mask
    train = manifest[(manifest.split == "train") & manifest.training_eligible].copy()
    validation = manifest[(manifest.split == "validation") & manifest.training_eligible].copy()
    stochastic_validation = args.task in {"ssl", "multitask"}
    train_dataset = CachedLUSPretextDataset(
        ROI_CACHE, train, args.task, True, args.image_size
    )
    validation_dataset = CachedLUSPretextDataset(
        ROI_CACHE, validation, args.task, stochastic_validation, args.image_size
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_loader_options = loader_options(args.workers, device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        **data_loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        **data_loader_options,
    )

    model = make_model(args.task, args.queue_size).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=2e-4,
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_state = None
    best_score = float("inf") if args.task == "ssl" else -float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, args.task, optimizer, scaler, device)
        set_seed(args.seed + epoch)
        validation_metrics = validate(model, validation_loader, args.task, device)
        row = {"epoch": epoch, **train_metrics, **validation_metrics}
        history.append(row)
        score = (
            validation_metrics["validation_loss"]
            if args.task == "ssl"
            else validation_metrics["validation_dice"]
        )
        improved = score < best_score if args.task == "ssl" else score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = cpu_state(model)
        print(
            f"epoch={epoch}/{args.epochs} loss={row['train_loss']:.6f} "
            f"validation_loss={row['validation_loss']:.6f} "
            f"validation_dice={row['validation_dice']:.6f}",
            flush=True,
        )
    if best_state is None:
        raise RuntimeError("No pretext checkpoint selected")
    model.load_state_dict(best_state)

    checkpoint = CACHE / f"resnet18_lus_{args.task}_encoder.pt"
    torch.save(export_resnet18_encoder(model, args.task), checkpoint)
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output / "training_history.csv", index=False, lineterminator="\n")
    manifest.to_csv(output / "data_manifest.csv", index=False, lineterminator="\n")

    deterministic_validation = manifest[manifest.split == "validation"].copy()
    projection_rows = deterministic_validation
    if len(projection_rows) > 1200:
        projection_rows = projection_rows.sample(1200, random_state=args.seed)
    projection = representation_projection(
        model,
        args.task,
        projection_rows,
        args.image_size,
        batch_size,
        args.workers,
        device,
    )
    projection.to_csv(output / "representation_pca.csv", index=False, lineterminator="\n")
    save_pca_figure(projection, figures / "representation_pca.png")
    save_annotation_contact_sheet(deterministic_validation, figures / "annotation_qc.png")
    save_training_curves(history_frame, args.task, figures / "training_curves.png")

    predictions = pd.DataFrame()
    final_validation_metrics = history_frame.iloc[best_epoch - 1].to_dict()
    if args.task in {"segmentation", "multitask"}:
        evaluation_rows = validation if args.task == "segmentation" else deterministic_validation
        evaluation_dataset = CachedLUSPretextDataset(
            ROI_CACHE, evaluation_rows, args.task, False, args.image_size
        )
        evaluation_loader = DataLoader(
            evaluation_dataset,
            batch_size=batch_size,
            **data_loader_options,
        )
        predictions = segmentation_predictions(
            model, evaluation_loader, args.task, device
        )
        predictions.to_csv(
            output / "validation_predictions.csv", index=False, lineterminator="\n"
        )
        final_validation_metrics["validation_dice_deterministic"] = float(predictions.dice.mean())
        final_validation_metrics["validation_iou_deterministic"] = float(predictions.iou.mean())
        save_segmentation_examples(
            model,
            args.task,
            deterministic_validation,
            args.image_size,
            device,
            figures / "segmentation_examples.png",
        )

    config = {
        "experiment_id": experiment_id,
        "seed": args.seed,
        "dataset": "LUS-7Seg complete",
        "task": args.task,
        "architecture": "torchvision ResNet-18 ImageNet",
        "subjects": int(manifest.patient_id.nunique()),
        "images": int(len(manifest)),
        "liver_masks": int(manifest.has_liver_mask.sum()),
        "gallbladder_only_masks": int((~manifest.has_liver_mask).sum()),
        "epochs": args.epochs,
        "batch_size": batch_size,
        "data_loader_workers": args.workers,
        "roi_cache_manifest_sha256": cache_metadata["manifest_sha256"],
        "image_size": args.image_size,
        "optimizer": "AdamW(lr=2e-4, weight_decay=1e-4)",
        "roi": "bounding box of any annotated anatomy plus 8 percent margin",
        "liver_mask": "red channel of companion PNG",
        "ssl": "MoCo-style momentum encoder; queue=4096; temperature=0.2",
        "multitask_loss": "contrastive + BCE-Dice on valid liver masks",
        "selection": "lowest validation contrastive loss"
        if args.task == "ssl"
        else "highest validation Dice",
    }
    (output / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    metrics = {
        "task": args.task,
        "lus_subjects": int(manifest.patient_id.nunique()),
        "lus_images": int(len(manifest)),
        "liver_masks": int(manifest.has_liver_mask.sum()),
        "gallbladder_only_masks": int((~manifest.has_liver_mask).sum()),
        "train_subjects": int(train.patient_id.nunique()),
        "train_images": int(len(train)),
        "validation_subjects": int(validation.patient_id.nunique()),
        "validation_images": int(len(validation)),
        "best_epoch": best_epoch,
        "dataset_sha256": file_sha256(LUS_ZIP),
        "split_sha256": lus_subject_split_hash(manifest),
        "checkpoint_sha256": file_sha256(checkpoint),
        "roi_cache_manifest_sha256": cache_metadata["manifest_sha256"],
        **{
            key: float(value)
            for key, value in final_validation_metrics.items()
            if key != "epoch" and pd.notna(value)
        },
    }
    write_json(output / "metrics.json", metrics)
    environment = environment_snapshot()
    environment["git_commit"] = start_commit
    environment["git_status_at_start"] = start_status
    environment["runtime_seconds"] = time.perf_counter() - started
    write_json(output / "environment.json", environment)
    primary_name = "validation_contrastive_loss" if args.task == "ssl" else "validation_dice"
    primary_value = float(metrics[primary_name])
    summary = f"""# {experiment_id}: preentrenamiento LUS-7Seg {args.task}

- Estado: completed
- Corpus: {metrics['lus_subjects']} sujetos y {metrics['lus_images']} imagenes.
- Mascaras hepaticas validas: {metrics['liver_masks']}; solo vesicula: {metrics['gallbladder_only_masks']}.
- Split: {metrics['train_subjects']} sujetos de entrenamiento y {metrics['validation_subjects']} de validacion.
- Objetivo primario: {primary_name} = {primary_value:.4f}; mejor epoca {best_epoch}.
- Checkpoint SHA-256: `{metrics['checkpoint_sha256']}`.
- Split SHA-256: `{metrics['split_sha256']}`.
- Duracion: {environment['runtime_seconds']:.1f} segundos en {environment['cuda_device'] or 'CPU'}.
- Commit: `{start_commit}`.

Este objetivo no usa etiquetas de esteatosis. Su utilidad se determina solo en
la transferencia posterior a Byra bajo los mismos folds por paciente. Las
figuras se seleccionan por regla deterministica de vista, no por mejor aspecto.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    append_registry(
        ROOT / "experiments/registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": f"hepatic_pretraining_lus_{args.task}",
            "dataset": "lus_7seg",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": start_commit[:12],
            "split_hash": metrics["split_sha256"],
            "primary_metric": primary_name,
            "primary_value": primary_value,
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"{metrics['lus_subjects']} subjects; {metrics['lus_images']} images; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments/EXPERIMENT_LOG.md",
        f"""## {experiment_id} - preentrenamiento LUS {args.task}

- Estado: `completed`
- Corpus: {metrics['lus_subjects']} sujetos/{metrics['lus_images']} imagenes; {metrics['liver_masks']} mascaras hepaticas.
- Objetivo primario: {primary_name} {primary_value:.4f}; mejor epoca {best_epoch}.
- Duracion: {environment['runtime_seconds']:.1f} segundos en {environment['cuda_device'] or 'CPU'}.
- Artefactos: `experiments/results/{experiment_id}/`
""",
    )
    print(f"experiment_id={experiment_id}")
    print(f"{primary_name}={primary_value:.6f}")
    print(f"checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
