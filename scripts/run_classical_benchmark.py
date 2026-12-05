from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from nafld_benchmark.classical import run_nested_patient_cv
from nafld_benchmark.data import load_byra, preprocess_byra_sector, sample_manifest
from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.features import (
    extract_hog,
    extract_lbp,
    extract_radiomics,
)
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
    parser.add_argument("--feature", choices=["lbp", "hog", "radiomics", "combined"], required=True)
    parser.add_argument("--model", choices=["svm_rbf", "random_forest", "xgboost"], required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--bootstrap", type=int)
    return parser.parse_args()


def prepare_data(
    config: dict, *, root: Path = ROOT, cache: Path = CACHE,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    array_path = cache / "preprocessed.npz"
    manifest_path = cache / "manifest.csv"
    split_path = cache / "splits.csv"
    if array_path.exists() and manifest_path.exists() and split_path.exists():
        arrays = np.load(array_path)
        return (
            arrays["images"],
            arrays["masks"],
            pd.read_csv(manifest_path),
            pd.read_csv(split_path),
        )

    samples = load_byra(root / config["data"]["mat_path"])
    processed = [
        preprocess_byra_sector(sample.image, config["data"]["image_size"])
        for sample in tqdm(samples, desc="Preprocessing Byra")
    ]
    images = np.stack([item[0] for item in processed])
    masks = np.stack([item[1] for item in processed])
    manifest = sample_manifest(samples)
    splits = make_outer_splits(
        manifest,
        config["split"]["outer_folds"],
        config["experiment"]["seed"],
    )
    np.savez_compressed(array_path, images=images, masks=masks)
    manifest.to_csv(manifest_path, index=False, lineterminator="\n")
    save_splits(splits, split_path)
    return images, masks, manifest, splits


def feature_matrix(
    family: str, images: np.ndarray, masks: np.ndarray, config: dict, *, cache: Path = CACHE,
) -> tuple[np.ndarray, list[str]]:
    path = cache / f"features_{family}.joblib"
    if path.exists():
        cached = joblib.load(path)
        return cached["values"], cached["names"]

    if family == "combined":
        parts = [
            feature_matrix(name, images, masks, config, cache=cache)
            for name in ["lbp", "hog", "radiomics"]
        ]
        values = np.concatenate([part[0] for part in parts], axis=1)
        names = [name for part in parts for name in part[1]]
    else:
        rows = []
        names = None
        for image, mask in tqdm(zip(images, masks), total=len(images), desc=f"Extracting {family}"):
            if family == "lbp":
                values, current_names = extract_lbp(image, mask)
            elif family == "hog":
                values, current_names = extract_hog(image, mask)
            else:
                values, current_names = extract_radiomics(
                    image, mask, ROOT / config["features"]["radiomics_config"]
                )
            if names is not None and names != current_names:
                raise RuntimeError("Feature names changed between samples")
            names = current_names
            rows.append(values)
        values = np.stack(rows)
        names = names or []
    joblib.dump({"values": values, "names": names}, path, compress=3)
    return values, names


def main() -> None:
    started_at = time.perf_counter()
    args = parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.bootstrap is not None:
        config["uncertainty"]["bootstrap_replicates"] = args.bootstrap
    experiment_id = args.experiment_id or next_experiment_id(
        ROOT / "experiments" / "registry.csv"
    )
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(f"Experiment output already exists: {output}")
    figures = output / "figures"
    figures.mkdir(parents=True)

    images, masks, manifest, splits = prepare_data(config)
    features, names = feature_matrix(args.feature, images, masks, config)
    metadata = manifest[["sample_id", "patient_id", "label", "fat_percent"]].copy()
    predictions, fold_metrics, tuning = run_nested_patient_cv(
        features,
        metadata,
        splits,
        args.model,
        config["experiment"]["seed"],
        config["split"]["inner_folds"],
    )
    intervals = stratified_patient_bootstrap(
        predictions,
        config["uncertainty"]["bootstrap_replicates"],
        config["experiment"]["seed"],
    )

    effective_config = {**config, "run": {"feature": args.feature, "model": args.model}}
    (output / "config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
    )
    manifest.to_csv(output / "data_manifest.csv", index=False, lineterminator="\n")
    splits.to_csv(output / "splits.csv", index=False, lineterminator="\n")
    predictions.to_csv(output / "predictions_patient.csv", index=False, lineterminator="\n")
    fold_metrics.to_csv(output / "metrics_by_fold.csv", index=False, lineterminator="\n")
    tuning.assign(parameters=tuning["parameters"].astype(str)).to_csv(
        output / "tuning.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame({"feature_name": names}).to_csv(
        output / "feature_names.csv", index=False, lineterminator="\n"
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
    summary = f"""# {experiment_id}: {args.feature} + {args.model}

- Estado: completed
- Dataset: Byra 2018, 55 pacientes, 550 imagenes B-mode
- Split: cinco folds externos por paciente, hash `{split_hash(splits)}`
- Calibracion: Platt con predicciones internas por paciente
- AUROC: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Brier: {brier['value']:.3f} (IC95% {brier['ci_low']:.3f}-{brier['ci_high']:.3f})
- Duracion: {environment['runtime_seconds']:.1f} segundos
- Commit de codigo: `{commit}`

Este resultado es retrospectivo y exploratorio. La cohorte es pequena y no
demuestra generalizacion externa ni utilidad clinica.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    append_registry(
        ROOT / "experiments" / "registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": f"{args.feature}+{args.model}",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_hash(splits),
            "primary_metric": "patient_auroc",
            "primary_value": auroc["value"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Nested patient CV; Platt calibration; bootstrap CI; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments" / "EXPERIMENT_LOG.md",
        f"""## {experiment_id} - {args.feature} + {args.model}

- Estado: `completed`
- AUROC paciente: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Brier: {brier['value']:.3f} (IC95% {brier['ci_low']:.3f}-{brier['ci_high']:.3f})
- Duracion: {environment['runtime_seconds']:.1f} segundos
- Artefactos: `experiments/results/{experiment_id}/`
- Decision: conservar como baseline bajo el protocolo congelado.
""",
    )
    print(f"experiment_id={experiment_id}")
    print(f"patient_auroc={auroc['value']:.6f}")
    print(f"artifact_dir={output}")


if __name__ == "__main__":
    main()
