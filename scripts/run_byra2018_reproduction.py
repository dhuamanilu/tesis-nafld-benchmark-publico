from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import yaml
from timm.data import resolve_model_data_config
from tqdm import tqdm

from nafld_benchmark.byra2018 import (
    model_state_sha256,
    paired_patient_bootstrap,
    run_byra_loocv_svm,
)
from nafld_benchmark.data import (
    load_byra,
    preprocess_byra_paper_minimal,
    preprocess_byra_sector,
    sample_manifest,
)
from nafld_benchmark.evaluation import stratified_patient_bootstrap
from nafld_benchmark.plots import (
    save_evaluation_figures,
    save_preprocessing_contact_sheet,
)
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import (
    append_markdown_log,
    append_registry,
    environment_snapshot,
    git_revision,
    next_experiment_id,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/byra2018_reproduction.yaml")
    parser.add_argument("--experiment-id")
    parser.add_argument(
        "--preprocessing",
        choices=["paper_minimal_v1", "sector_v1"],
        help="Override the frozen preprocessing for a declared sensitivity run.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--force-features", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_images(samples, name: str, image_size: int) -> np.ndarray:
    if name == "paper_minimal_v1":
        function = preprocess_byra_paper_minimal
    elif name == "sector_v1":
        function = preprocess_byra_sector
    else:
        raise ValueError(f"Unknown preprocessing: {name}")
    return np.stack(
        [
            function(sample.image, image_size=image_size)[0]
            for sample in tqdm(samples, desc=f"Preprocessing {name}")
        ]
    )


def extract_features(
    images: np.ndarray,
    architecture: str,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(20260619)
    model = timm.create_model(
        architecture,
        pretrained=True,
        num_classes=0,
        global_pool="avg",
    )
    state_hash = model_state_sha256(model.state_dict().items())
    data_config = resolve_model_data_config(model)
    mean = torch.tensor(data_config["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(data_config["std"], dtype=torch.float32).view(1, 3, 1, 1)
    model = model.eval().to(device)
    rows = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(images), batch_size), desc="Inception features"):
            batch = torch.from_numpy(images[start : start + batch_size]).float()
            batch = batch.unsqueeze(1).repeat(1, 3, 1, 1).div_(255.0)
            batch = ((batch - mean) / std).to(device)
            output = model(batch)
            rows.append(output.detach().cpu().numpy())
    features = np.concatenate(rows).astype(np.float32)
    pretrained = model.pretrained_cfg
    provenance = {
        "architecture": architecture,
        "library": "timm",
        "timm_version": timm.__version__,
        "model_state_sha256": state_hash,
        "feature_shape": list(features.shape),
        "resolved_data_config": {
            key: data_config[key]
            for key in ["input_size", "interpolation", "mean", "std", "crop_pct"]
            if key in data_config
        },
        "pretrained_source": {
            key: pretrained.get(key)
            for key in ["hf_hub_id", "url", "architecture", "tag"]
            if pretrained.get(key)
        },
    }
    return features, provenance


def save_selection_figure(tuning: pd.DataFrame, path: Path) -> None:
    selected = tuning[tuning["selected"]].copy()
    selected["setting"] = selected.apply(
        lambda row: f"{row['kernel']} C={row['C']:g}"
        + (f" g={row['gamma']}" if row["kernel"] == "rbf" else ""),
        axis=1,
    )
    counts = selected["setting"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, max(3.5, 0.42 * len(counts))))
    counts.plot.barh(ax=ax, color="#287271")
    ax.set(xlabel="Folds LOOCV seleccionados", ylabel="Hiperparametros")
    ax.set_title("Seleccion interna del SVM")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.preprocessing:
        config["data"]["preprocessing"] = args.preprocessing
    preprocessing = config["data"]["preprocessing"]
    experiment_id = args.experiment_id or next_experiment_id(
        ROOT / "experiments" / "registry.csv"
    )
    output = ROOT / config["experiment"]["output_root"] / experiment_id
    if output.exists():
        raise FileExistsError(output)
    figures = output / "figures"
    figures.mkdir(parents=True)

    mat_path = ROOT / config["data"]["mat_path"]
    mat_hash = file_sha256(mat_path)
    samples = load_byra(mat_path)
    manifest = sample_manifest(samples)
    images = preprocess_images(samples, preprocessing, config["data"]["image_size"])

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    cache_dir = ROOT / "experiments" / "cache" / "byra2018_reproduction"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{preprocessing}_inception_resnet_v2.npz"
    cache_meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and cache_meta_path.exists() and not args.force_features:
        provenance = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if (
            provenance.get("dataset_sha256") != mat_hash
            or provenance.get("preprocessing") != preprocessing
            or provenance.get("timm_version") != timm.__version__
        ):
            raise RuntimeError("Feature cache provenance does not match this run")
        features = np.load(cache_path)["features"]
        provenance["cache_reused"] = True
    else:
        features, provenance = extract_features(
            images,
            config["model"]["architecture"],
            args.batch_size,
            device,
        )
        provenance.update(
            {
                "dataset_sha256": mat_hash,
                "preprocessing": preprocessing,
                "feature_array_sha256": sha256(features.tobytes()).hexdigest(),
            }
        )
        np.savez_compressed(cache_path, features=features)
        write_json(cache_meta_path, provenance)
    if features.shape[1] != config["model"]["expected_features"]:
        raise RuntimeError(f"Unexpected feature shape: {features.shape}")
    metadata = manifest[
        ["sample_id", "patient_id", "label", "fat_percent"]
    ].copy()
    result = run_byra_loocv_svm(
        features,
        metadata,
        config["svm"],
        config["validation"]["inner_folds"],
        config["experiment"]["seed"],
        progress=lambda current, total: print(
            f"LOOCV fold {current}/{total}", flush=True
        ),
    )
    predictions = result.patient_predictions.merge(
        metadata.groupby("patient_id", as_index=False)["fat_percent"].first(),
        on="patient_id",
        validate="one_to_one",
    )
    intervals = stratified_patient_bootstrap(
        predictions,
        config["uncertainty"]["bootstrap_replicates"],
        config["experiment"]["seed"],
    )

    comparisons = {}
    for comparator in config.get("comparators", []):
        path = ROOT / "experiments" / "results" / comparator / "predictions_patient.csv"
        if path.exists():
            comparisons[comparator] = paired_patient_bootstrap(
                pd.read_csv(path),
                predictions,
                config["uncertainty"]["bootstrap_replicates"],
                config["experiment"]["seed"],
            )

    effective_config = {
        **config,
        "run": {
            "experiment_id": experiment_id,
            "batch_size": args.batch_size,
            "device": str(device),
        },
    }
    (output / "config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
    )
    manifest.to_csv(output / "data_manifest.csv", index=False, lineterminator="\n")
    result.splits.to_csv(output / "splits.csv", index=False, lineterminator="\n")
    result.image_predictions.to_csv(
        output / "predictions_image.csv", index=False, lineterminator="\n"
    )
    predictions.to_csv(
        output / "predictions_patient.csv", index=False, lineterminator="\n"
    )
    result.fold_metrics.to_csv(
        output / "metrics_by_fold.csv", index=False, lineterminator="\n"
    )
    result.tuning.to_csv(output / "tuning.csv", index=False, lineterminator="\n")
    write_json(output / "metrics.json", intervals)
    write_json(output / "paired_comparisons.json", comparisons)
    write_json(output / "feature_provenance.json", provenance)
    environment = environment_snapshot()
    environment["runtime_seconds"] = time.perf_counter() - started
    environment["dataset_sha256"] = mat_hash
    environment["config_sha256"] = file_sha256(config_path)
    write_json(output / "environment.json", environment)

    save_evaluation_figures(predictions, figures)
    qc = np.linspace(0, len(images) - 1, 12, dtype=int)
    save_preprocessing_contact_sheet(
        [images[index] for index in qc],
        [manifest.iloc[index]["sample_id"] for index in qc],
        figures / "preprocessing_contact_sheet.png",
    )
    save_selection_figure(result.tuning, figures / "svm_selection.png")

    auroc = intervals["auroc"]
    comparison_lines = []
    for comparator, comparison in comparisons.items():
        comparison_lines.append(
            f"- Delta AUROC vs {comparator}: {comparison['auroc_difference']:+.3f} "
            f"(IC95% {comparison['ci_low']:+.3f} a {comparison['ci_high']:+.3f})"
        )
    commit, _ = git_revision()
    summary = f"""# {experiment_id}: reproduccion Byra 2018

- Estado: completed
- Metodo: Inception-ResNet-v2 ImageNet + SVM
- Preprocesamiento: `{preprocessing}`
- Validacion: LOOCV externo por paciente, cinco folds internos por paciente
- AUROC: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
- Referencia publicada sobre esta cohorte: 0.977 +/- 0.021
{chr(10).join(comparison_lines)}
- Duracion: {environment['runtime_seconds']:.1f} segundos
- Pesos SHA-256: `{provenance['model_state_sha256']}`
- Caracteristicas SHA-256: `{provenance['feature_array_sha256']}`
- Split SHA-256: `{split_hash(result.splits)}`
- Commit: `{commit}`

Reproduccion compatible, no bit a bit: el articulo no publico codigo, recorte,
grilla exacta ni formula de normalizacion. Resultado retrospectivo interno; no
demuestra generalizacion geografica ni SOTA clinico.
"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    append_registry(
        ROOT / "experiments" / "registry.csv",
        {
            "experiment_id": experiment_id,
            "date": pd.Timestamp.today().date().isoformat(),
            "status": "completed",
            "family": "byra2018_inception_resnet_v2_svm",
            "dataset": "byra_2018",
            "config": str((output / "config.yaml").relative_to(ROOT)).replace("\\", "/"),
            "git_commit": commit[:12],
            "split_hash": split_hash(result.splits),
            "primary_metric": "patient_auroc",
            "primary_value": auroc["value"],
            "artifact_dir": str(output.relative_to(ROOT)).replace("\\", "/"),
            "notes": f"Patient LOOCV; {preprocessing}; {environment['runtime_seconds']:.1f}s",
        },
    )
    append_markdown_log(
        ROOT / "experiments" / "EXPERIMENT_LOG.md",
        f"""## {experiment_id} - reproduccion Byra 2018

- Estado: `completed`
- Metodo: Inception-ResNet-v2 ImageNet + SVM, `{preprocessing}`
- AUROC paciente: {auroc['value']:.3f} (IC95% {auroc['ci_low']:.3f}-{auroc['ci_high']:.3f})
{chr(10).join(comparison_lines)}
- Duracion: {environment['runtime_seconds']:.1f} segundos en {environment['cuda_device'] or 'CPU'}
- Artefactos: `experiments/results/{experiment_id}/`
""",
    )
    print(json.dumps({"experiment_id": experiment_id, "auroc": auroc, "output": str(output)}))


if __name__ == "__main__":
    main()
