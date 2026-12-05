from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from nafld_benchmark.calibration import IMAGE_MEAN, SCORE_MEAN
from nafld_benchmark.image_quality import INDICATORS, describe_image, error_groups, summarize_patients
from nafld_benchmark.paired import align_predictions, differences, draw_weights, metric_intervals, stratified_draws, weighted_metrics
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import append_markdown_log, append_registry, array_sha256, file_sha256, git_revision, next_experiment_id, write_json


ROOT = Path(__file__).resolve().parents[1]
MODELS = [f"{f}+{m}" for f in ("lbp", "hog", "radiomics", "combined")
          for m in ("svm_rbf", "random_forest", "xgboost")]
MODELS += [f"transfer+{m}" for m in ("resnet18", "efficientnet_b0", "mobilenet_v3_small")]


def source_runs(workspace, registry, config, series):
    if registry.experiment_id.duplicated().any():
        raise ValueError("Duplicate registry IDs")
    if series == "historical":
        ids = [f"EXP-20260619-{n:03d}" for n in range(1, 16)]
        selected = registry.set_index("experiment_id", drop=False).loc[ids]
        expected = MODELS
    else:
        expected = [f"closure+{name}" for name in MODELS]
        selected = registry.loc[registry.family.isin(expected)].set_index("family", drop=False)
        if len(selected) != len(expected) or selected.index.duplicated().any():
            raise ValueError("Exactly one completed closure source for each of the 15 models is required")
        selected = selected.loc[expected]
    if selected.family.tolist() != expected or not selected.status.eq("completed").all():
        raise ValueError("Missing or incomplete source runs")
    tables, rows = {}, []
    canonical = None
    for name, entry in zip(MODELS, selected.itertuples()):
        folder = (workspace / entry.artifact_dir).resolve()
        folder.relative_to(workspace / "experiments/results")
        if entry.dataset != "byra_2018" or entry.split_hash != config["split"]["expected_hash"]:
            raise ValueError(f"Different dataset or split for {name}")
        m = folder / "data_manifest.csv"
        s = folder / "splits.csv"
        p = folder / "predictions_patient.csv"
        cfg_path = folder / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        manifest_hash = sha256(m.read_text(encoding="utf-8").encode()).hexdigest()
        split = pd.read_csv(s)
        if manifest_hash != config["data"]["manifest_sha256_lf"] or split_hash(split) != entry.split_hash or len(split) != 55:
            raise ValueError(f"Unverified manifest or split for {name}")
        prediction = align_predictions(split, pd.read_csv(p))
        if series == "closure":
            state = json.loads((folder / "run_state.json").read_text(encoding="utf-8"))
            if (state["state"] != "completed" or cfg.get("protocol_version") != "plan_closure_v1"
                    or set(prediction.aggregation) != {IMAGE_MEAN} or set(prediction.calibration) != {"sigmoid"}):
                raise ValueError(f"Closure source has the wrong state or policy: {name}")
            hashes = json.loads((folder / "artifact_hashes.json").read_text(encoding="utf-8"))
            for source in [p, m, s, cfg_path, folder / "predictions_patient_sensitivity.csv",
                           folder / "calibration_diagnostics.csv"]:
                if file_sha256(source) != hashes[source.name]:
                    raise ValueError(f"Invalid artifact fingerprint for {name}: {source.name}")
        elif cfg["data"]["preprocessing_version"] != "byra_sector_v1":
            raise ValueError(f"Different preprocessing: {name}")
        if canonical is None:
            canonical = split
        tables[name] = (folder, align_predictions(canonical, prediction))
        rows.append({"model": name, "experiment_id": entry.experiment_id, "dataset": entry.dataset,
                     "split_hash": entry.split_hash, "manifest_sha256_lf": manifest_hash,
                     "predictions_sha256": file_sha256(p), "config_sha256": file_sha256(cfg_path),
                     "aggregation": IMAGE_MEAN if series == "closure" else SCORE_MEAN})
    return tables, pd.DataFrame(rows), canonical


def comparison_figures(samples, pair_table, work):
    names = list(samples)
    matrix = np.subtract.outer([s[0, 0] for s in samples.values()], [s[0, 0] for s in samples.values()])
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    limit = max(.01, abs(matrix).max())
    color = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=names,
           title="Diferencia AUROC: modelo de la fila menos modelo de la columna")
    ax.set_xticklabels(names, rotation=62, ha="right", fontsize=8)
    fig.colorbar(color, ax=ax, shrink=.75)
    fig.savefig(work / "auroc_difference_matrix.png", dpi=150)
    plt.close(fig)
    reference = names[0]
    frame = pair_table.query("reference == @reference and metric == 'auroc'")
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    y = np.arange(len(frame))
    ax.hlines(y, frame.ci_low, frame.ci_high, color="#2e6f90")
    ax.scatter(frame.value, y, color="#16435c")
    ax.axvline(0, color="0.45", linestyle="--")
    ax.set(yticks=y, yticklabels=frame.candidate, xlabel=f"Diferencia AUROC frente a {reference}",
           title="IC 95 % puntuales mediante remuestreo pareado de pacientes")
    ax.invert_yaxis()
    fig.savefig(work / "auroc_paired_forest.png", dpi=150)
    plt.close(fig)


def compare(tables, work, series, seed, replicates):
    labels = next(iter(tables.values()))[1].label.to_numpy()
    draws = stratified_draws(labels, replicates, seed)
    weights = draw_weights(draws)
    samples = {name: weighted_metrics(labels, pred.probability.to_numpy(), weights)
               for name, (_, pred) in tables.items()}
    pairs = differences(samples)
    pairs.to_csv(work / "paired_differences.csv", index=False)
    comparison_figures(samples, pairs, work)
    if series == "closure":
        sensitivity = []
        for name, (folder, primary) in tables.items():
            alternative = pd.read_csv(folder / "predictions_patient_sensitivity.csv")
            diag = pd.read_csv(folder / "calibration_diagnostics.csv")
            for method, aggregation in [("sigmoid", SCORE_MEAN), ("isotonic", IMAGE_MEAN)]:
                group = alternative.query("calibration == @method and aggregation == @aggregation")
                statuses = diag.query("calibration == @method and aggregation == @aggregation")
                if statuses.outer_fold.nunique() != 5 or len(statuses) != 5:
                    raise ValueError(f"Incomplete calibrator diagnostics for {name}")
                n_ok = int(statuses.status.eq("ok").sum())
                if n_ok < 5:
                    sensitivity.append({"model": name, "method": method, "aggregation": aggregation,
                                        "evaluable_folds": n_ok, "status": "incomplete_not_pooled"})
                    continue
                group = align_predictions(primary, group)
                delta = weighted_metrics(labels, group.probability.to_numpy(), weights) - samples[name]
                for metric, scores in metric_intervals(delta).items():
                    sensitivity.append({"model": name, "method": method, "aggregation": aggregation,
                                        "evaluable_folds": 5, "status": "ok", "metric": metric, **scores})
        pd.DataFrame(sensitivity).to_csv(work / "calibration_sensitivities.csv", index=False)
    return {"models": {name: metric_intervals(value) for name, value in samples.items()},
            "replicates": len(draws), "seed": seed, "draws_sha256": array_sha256(draws),
            "patients": len(labels), "pairs": len(pairs) // 3}


def quality(workspace, work, tables, config, seed, replicates):
    cache = workspace / "experiments/cache/byra_sector_v1"
    manifest_text = (cache / "manifest.csv").read_text(encoding="utf-8")
    if sha256(manifest_text.encode()).hexdigest() != config["data"]["manifest_sha256_lf"]:
        raise ValueError("Image cache manifest mismatch")
    manifest = pd.read_csv(cache / "manifest.csv")
    with np.load(cache / "preprocessed.npz", allow_pickle=False) as archive:
        images, masks = archive["images"], archive["masks"]
    for name, array in [("images", images), ("masks", masks)]:
        if len(array) != len(manifest) or array_sha256(array) != config["data"]["cache_fingerprints"][name]:
            raise ValueError("Image cache array mismatch")
    rows = manifest[["sample_id", "patient_id"]].join(
        pd.DataFrame(describe_image(image, mask) for image, mask in zip(images, masks)))
    patient = summarize_patients(rows)
    reference = manifest[["patient_id", "fat_percent"]].drop_duplicates()
    patient = patient.merge(reference, on="patient_id", validate="one_to_one")
    rows.to_csv(work / "image_indicators.csv", index=False)
    patient.to_csv(work / "patient_indicators.csv", index=False)
    all_groups, comparisons, scatter, rng = [], [], [], np.random.default_rng(seed)
    for name, (_, predictions) in tables.items():
        joined = error_groups(predictions, patient)
        all_groups.append(joined.assign(model=name))
        for error, correct in [("FP", "TN"), ("FN", "TP")]:
            for indicator in INDICATORS:
                left = joined.loc[joined.error_group == error, indicator].dropna().to_numpy()
                right = joined.loc[joined.error_group == correct, indicator].dropna().to_numpy()
                row = dict(model=name, comparison=f"{error}-{correct}", indicator=indicator,
                           n_error=len(left), n_correct=len(right))
                for prefix, values in [("error", left), ("correct", right)]:
                    if len(values):
                        q25, q50, q75 = np.percentile(values, [25, 50, 75])
                        row.update({f"{prefix}_median": q50, f"{prefix}_iqr": q75 - q25})
                if min(len(left), len(right)) >= 2:
                    delta = np.median(rng.choice(left, (replicates, len(left))), axis=1)
                    delta -= np.median(rng.choice(right, (replicates, len(right))), axis=1)
                    row.update(delta_median=np.median(left) - np.median(right),
                               ci_low=np.percentile(delta, 2.5), ci_high=np.percentile(delta, 97.5),
                               status="exploratory")
                else:
                    row["status"] = "too_few_patients"
                comparisons.append(row)
    groups = pd.concat(all_groups, ignore_index=True)
    groups.to_csv(work / "patient_error_groups.csv", index=False)
    pd.DataFrame(comparisons).to_csv(work / "quality_error_contrasts.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for indicator, ax in zip(INDICATORS, axes.flat):
        pair = patient[[indicator, "fat_percent"]].dropna()
        rho = spearmanr(pair[indicator], pair.fat_percent).statistic if pair.nunique().min() > 1 else None
        scatter.append(dict(indicator=indicator, n=len(pair), spearman_rho=rho))
        ax.scatter(pair.fat_percent, pair[indicator], s=13, alpha=.7)
        ax.set(xlabel="Grasa histologica (%)", title=indicator)
    axes.flat[-1].set_axis_off()
    fig.savefig(work / "quality_vs_histology.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    panel = groups[groups.model == MODELS[0]]
    for indicator, ax in zip(INDICATORS, axes.flat):
        for pos, key in enumerate(["TN", "FP", "TP", "FN"], 1):
            values = panel.loc[panel.error_group == key, indicator].dropna()
            if len(values):
                ax.boxplot(values, positions=[pos], widths=.55)
        ax.set(xticks=[1, 2, 3, 4], xticklabels=["TN", "FP", "TP", "FN"], title=indicator)
    axes.flat[-1].set_axis_off()
    fig.suptitle("Distribuciones por grupo de error: LBP + SVM")
    fig.savefig(work / "quality_error_distributions.png", dpi=150)
    plt.close(fig)
    return {"patients": len(patient), "images": len(rows), "replicates": replicates, "seed": seed,
            "histology_correlations": scatter, "indicators": INDICATORS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--analysis", choices=["historical", "closure", "quality"], required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                               cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit the reviewed analysis before execution")
    config = yaml.safe_load((ROOT / "configs/byra_plan_closure.yaml").read_text(encoding="utf-8"))
    registry_path = workspace / "experiments/registry.csv"
    series = "closure" if args.analysis == "quality" else args.analysis
    tables, provenance, splits = source_runs(workspace, pd.read_csv(registry_path), config, series)
    now = datetime.now(timezone(timedelta(hours=-5)))
    experiment = next_experiment_id(registry_path, today=now.date())
    if not re.fullmatch(r"EXP-\d{8}-\d{3}", experiment):
        raise ValueError("Invalid experiment ID")
    work = workspace / "experiments/work" / experiment
    output = workspace / "experiments/results" / experiment
    if output.exists():
        raise FileExistsError(output)
    work.mkdir(parents=True, exist_ok=False)
    try:
        commit, _ = git_revision(ROOT)
        env = {"git_commit": commit, "hostname": platform.node(), "cpu": platform.processor(),
               "platform": platform.platform(), "python": sys.version, "gpu_used": False,
               "packages": {name: version(name) for name in
                            ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn"]}}
        seed, reps = config["experiment"]["seed"], config["uncertainty"]["bootstrap_replicates"]
        provenance.to_csv(work / "source_runs.csv", index=False)
        splits.to_csv(work / "splits.csv", index=False)
        write_json(work / "environment.json", env)
        write_json(work / "config.json", {"analysis": args.analysis, "seed": seed, "replicates": reps, "split_hash": split_hash(splits)})
        summary = f"## {experiment} - analisis {args.analysis}\n\nFuentes: 15 alternativas Byra y {len(splits)} pacientes en evaluacion interna.\n"
        if args.analysis == "quality":
            metrics = quality(workspace, work, tables, config, seed, reps)
            summary += ("Indicadores tecnicos calculados en el sector erosionado, agregados por paciente. "
                        "Contrastes FP-TN y FN-TP exploratorios, sin interpretar asociaciones como efectos causales o calidad clinica.\n")
            key, value = "patients_with_indicators", metrics["patients"]
        else:
            metrics = compare(tables, work, series, seed, reps)
            summary += ("105 pares y remuestreo compartido estratificado por paciente. IC 95 % puntuales y "
                        "condicionados a predicciones OOF, no pruebas simultaneas ni validacion externa.\n")
            key, value = "n_paired_comparisons", metrics["pairs"]
        write_json(work / "metrics.json", metrics)
        (work / "summary.md").write_text(summary, encoding="utf-8")
        write_json(work / "artifact_hashes.json", {p.name: file_sha256(p) for p in work.iterdir() if p.is_file()})
        work.rename(output)
        append_registry(registry_path, {"experiment_id": experiment, "date": now.date().isoformat(),
            "status": "completed", "family": f"closure_analysis+{args.analysis}", "dataset": "byra_2018",
            "config": (output / "config.json").relative_to(workspace).as_posix(), "git_commit": commit[:12],
            "split_hash": split_hash(splits), "primary_metric": key, "primary_value": value,
            "artifact_dir": output.relative_to(workspace).as_posix(), "notes": "No retraining, patient-level analysis"})
        append_markdown_log(workspace / "experiments/EXPERIMENT_LOG.md", summary)
        write_json(output / "run_state.json", {"state": "completed", "experiment_id": experiment})
        print(json.dumps({"experiment_id": experiment, "artifact_dir": str(output)}))
    except (Exception, KeyboardInterrupt) as error:
        folder, state = (work, "incomplete") if work.exists() else (output, "registration_incomplete")
        write_json(folder / "run_state.json", {"state": state, "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
