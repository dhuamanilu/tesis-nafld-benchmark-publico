from __future__ import annotations

import argparse
from hashlib import sha256
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from nafld_benchmark.data import load_byra, preprocess_byra_sector, sample_manifest
from nafld_benchmark.deep import prediction_loader, predict_logits, train_model
from nafld_benchmark.evaluation import binary_metrics, choose_threshold, stratified_patient_bootstrap
from nafld_benchmark.plots import save_evaluation_figures, save_preprocessing_contact_sheet
from nafld_benchmark.splits import make_outer_splits, save_splits, split_hash
from nafld_benchmark.tracking import (
    append_markdown_log,
    append_registry,
    environment_snapshot,
    git_revision,
    next_experiment_id,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiments" / "cache" / "byra_sector_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/byra_benchmark.yaml")
    parser.add_argument(
        "--architecture",
        choices=["resnet18", "efficientnet_b0", "mobilenet_v3_small"],
        required=True,
    )
    parser.add_argument("--experiment-id")
    parser.add_argument("--head-epochs", type=int)
    parser.add_argument("--finetune-epochs", type=int)
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--initialization-label")
    parser.add_argument("--split-seed", type=int)
    return parser.parse_args()


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(
    config: dict, split_seed: int | None = None
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    array_path = CACHE / "preprocessed.npz"
    manifest_path = CACHE / "manifest.csv"
    default_seed = int(config["experiment"]["seed"])
    effective_seed = default_seed if split_seed is None else int(split_seed)
    split_path = (
        CACHE / "splits.csv"
        if effective_seed == default_seed
        else CACHE / f"splits_seed_{effective_seed}.csv"
    )
    if not (array_path.exists() and manifest_path.exists()):
        CACHE.mkdir(parents=True, exist_ok=True)
        samples = load_byra(ROOT / config["data"]["mat_path"])
        processed = [
            preprocess_byra_sector(sample.image, config["data"]["image_size"])
            for sample in samples
        ]
        np.savez_compressed(
            array_path,
            images=np.stack([item[0] for item in processed]),
            masks=np.stack([item[1] for item in processed]),
        )
        manifest = sample_manifest(samples)
        manifest.to_csv(manifest_path, index=False, lineterminator="\n")
    else:
        manifest = pd.read_csv(manifest_path)
    if not split_path.exists():
        splits = make_outer_splits(
            manifest, config["split"]["outer_folds"], effective_seed
        )
        save_splits(splits, split_path)
    return (
        np.load(array_path)["images"],
        pd.read_csv(manifest_path),
        pd.read_csv(split_path),
    )


def patient_logits(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"))
        .sort_values("patient_id")
    )


def main() -> None:
    started_at = time.perf_counter()
    args = parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    deep_config = config["deep_models"]
    if args.head_epochs is not None:
        deep_config["max_epochs_head"] = args.head_epochs
    if args.finetune_epochs is not None:
        deep_config["max_epochs_finetune"] = args.finetune_epochs
    experiment_id = args.experiment_id or next_experiment_id(
        ROOT / "experiments" / "registry.csv"
    )
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)

    split_seed = args.split_seed or int(config["experiment"]["seed"])
    images, manifest, splits = prepare_data(config, split_seed)
    metadata = manifest[["sample_id", "patient_id", "label", "fat_percent"]].copy()
    fold_map = splits.set_index("patient_id")["outer_fold"]
    outer_assignment = metadata["patient_id"].map(fold_map).to_numpy()
    all_predictions = []
    all_history = []
    fold_metrics = []
    seed = split_seed

    for outer_fold in sorted(splits["outer_fold"].unique()):
        outer_train = np.flatnonzero(outer_assignment != outer_fold)
        outer_test = np.flatnonzero(outer_assignment == outer_fold)
        patient_table = (
            metadata.iloc[outer_train][["patient_id", "label"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        inner = StratifiedKFold(
            config["split"]["inner_folds"], shuffle=True, random_state=seed + outer_fold
        )
        oof_parts = []
        selected_epochs = []
        for inner_fold, (inner_train_rows, inner_validation_rows) in enumerate(
            inner.split(patient_table, patient_table["label"])
        ):
            train_patients = set(patient_table.iloc[inner_train_rows]["patient_id"])
            validation_patients = set(
                patient_table.iloc[inner_validation_rows]["patient_id"]
            )
            train_indices = np.asarray(
                [index for index in outer_train if metadata.iloc[index].patient_id in train_patients]
            )
            validation_indices = np.asarray(
                [index for index in outer_train if metadata.iloc[index].patient_id in validation_patients]
            )
            result = train_model(
                args.architecture,
                images,
                metadata,
                train_indices,
                validation_indices,
                deep_config["batch_size"],
                deep_config["max_epochs_head"],
                deep_config["max_epochs_finetune"],
                deep_config["early_stopping_patience"],
                seed + outer_fold * 100 + inner_fold,
                encoder_checkpoint=args.encoder_checkpoint,
            )
            history = result.history.copy()
            history["outer_fold"] = outer_fold
            history["inner_fold"] = inner_fold
            history["stage"] = "inner"
            all_history.append(history)
            selected_epochs.append(result.best_epoch + 1)
            loader = prediction_loader(
                images, metadata, validation_indices, deep_config["batch_size"]
            )
            oof_parts.append(predict_logits(result.model, loader))
            del result
            torch.cuda.empty_cache()

        oof = patient_logits(pd.concat(oof_parts, ignore_index=True))
        calibrator = LogisticRegression(random_state=seed).fit(
            oof[["logit"]], oof["label"]
        )
        oof_probability = calibrator.predict_proba(oof[["logit"]])[:, 1]
        threshold = choose_threshold(oof["label"].to_numpy(), oof_probability)
        final_epochs = max(3, int(np.median(selected_epochs)))
        final = train_model(
            args.architecture,
            images,
            metadata,
            outer_train,
            None,
            deep_config["batch_size"],
            deep_config["max_epochs_head"],
            deep_config["max_epochs_finetune"],
            deep_config["early_stopping_patience"],
            seed + outer_fold * 1000,
            fixed_epochs=final_epochs,
            encoder_checkpoint=args.encoder_checkpoint,
        )
        history = final.history.copy()
        history["outer_fold"] = outer_fold
        history["inner_fold"] = -1
        history["stage"] = "outer_final"
        all_history.append(history)
        test = patient_logits(
            predict_logits(
                final.model,
                prediction_loader(images, metadata, outer_test, deep_config["batch_size"]),
            )
        )
        test["probability"] = calibrator.predict_proba(test[["logit"]])[:, 1]
        test["threshold"] = threshold
        test["prediction"] = (test["probability"] >= threshold).astype(int)
        test["outer_fold"] = outer_fold
        test["selected_epochs"] = final_epochs
        all_predictions.append(test)
        fold_metrics.append(
            {
                "outer_fold": outer_fold,
                **binary_metrics(test["label"], test["probability"], test["prediction"]),
            }
        )
        del final
        torch.cuda.empty_cache()

    predictions = pd.concat(all_predictions, ignore_index=True).sort_values("patient_id")
    if len(predictions) != 55 or predictions["patient_id"].duplicated().any():
        raise RuntimeError("Deep outer predictions are not one row per patient")
    intervals = stratified_patient_bootstrap(
        predictions,
        config["uncertainty"]["bootstrap_replicates"],
        seed,
    )
    initialization = args.initialization_label or (
        "hepatic_encoder" if args.encoder_checkpoint else "ImageNet"
    )
    effective_config = {
        **config,
        "run": {
            "family": "transfer_learning",
            "architecture": args.architecture,
            "initialization": initialization,
            "encoder_checkpoint": args.encoder_checkpoint,
            "encoder_checkpoint_sha256": file_sha256(ROOT / args.encoder_checkpoint)
            if args.encoder_checkpoint
            else None,
            "split_seed": split_seed,
        },
    }
    (output / "config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
    )
    manifest.to_csv(output / "data_manifest.csv", index=False, lineterminator="\n")
    splits.to_csv(output / "splits.csv", index=False, lineterminator="\n")
    predictions.to_csv(output / "predictions_patient.csv", index=False, lineterminator="\n")
    pd.DataFrame(fold_metrics).to_csv(
        output / "metrics_by_fold.csv", index=False, lineterminator="\n"
    )
    pd.concat(all_history, ignore_index=True).to_csv(
        output / "training_history.csv", index=False, lineterminator="\n"
    )
    write_json(output / "metrics.json", intervals)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started_at
    write_json(output / "environment.json", environment)
    save_evaluation_figures(predictions, figures)
    qc_indices = np.linspace(0, len(images) - 1, 12, dtype=int)
    save_preprocessing_contact_sheet(
        [images[index] for index in qc_indices],
        [manifest.iloc[index]["sample_id"] for index in qc_indices],
        figures / "preprocessing_contact_sheet.png",
    )

    auroc = intervals["auroc"]
    brier = intervals["brier"]
    commit, _ = git_revision()
    summary = f"""# {experiment_id}: {args.architecture} con transferencia {initialization}

- Estado: completed
- Dataset: Byra 2018, 55 pacientes, 550 imagenes B-mode
- Validacion: cinco folds externos y tres internos por paciente
- AUROC: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Brier: {brier['value']:.3f} (IC95% {brier['ci_low']:.3f}-{brier['ci_high']:.3f})
- Duracion: {environment['runtime_seconds']:.1f} segundos
- Dispositivo: {environment['cuda_device'] or 'CPU'}
- Commit: `{commit}`

Resultado retrospectivo y exploratorio; no demuestra generalizacion externa.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    append_registry(
        ROOT / "experiments" / "registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": f"transfer+{args.architecture}+{initialization.lower()}",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_hash(splits),
            "primary_metric": "patient_auroc",
            "primary_value": auroc["value"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Nested patient CV; {initialization}; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments" / "EXPERIMENT_LOG.md",
        f"""## {experiment_id} - transferencia {args.architecture}

- Estado: `completed`
- AUROC paciente: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Brier: {brier['value']:.3f} (IC95% {brier['ci_low']:.3f}-{brier['ci_high']:.3f})
- Duracion: {environment['runtime_seconds']:.1f} segundos en {environment['cuda_device'] or 'CPU'}
- Artefactos: `experiments/results/{experiment_id}/`
""",
    )
    print(f"experiment_id={experiment_id}")
    print(f"patient_auroc={auroc['value']:.6f}")
    print(f"artifact_dir={output}")


if __name__ == "__main__":
    main()
