"""Error analysis by histological fat and per-patient image consistency (plan 2.5.6).

Uses the out-of-fold predictions of the 15 plan_closure_v1 alternatives. No
retraining. Rates by stratum use Wilson intervals. Differences and
correlations use a patient bootstrap with the protocol seed.
"""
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
from scipy.stats import norm, spearmanr
import yaml

try:
    from .run_plan_analysis import MODELS, ROOT, source_runs
except ImportError:
    from run_plan_analysis import MODELS, ROOT, source_runs
from nafld_benchmark.splits import split_hash
from nafld_benchmark.tracking import append_markdown_log, append_registry, file_sha256, git_revision, next_experiment_id, write_json


STRATA = [("negativo", -np.inf, 5.0), ("S1", 5.0, 34.0), ("S2", 34.0, 67.0), ("S3", 67.0, np.inf)]
FOCUS = ["transfer+resnet18", "lbp+svm_rbf"]


def stratum(fat: pd.Series) -> pd.Series:
    labels = pd.Series(index=fat.index, dtype=object)
    for name, low, high in STRATA:
        labels[(fat >= low) & (fat < high)] = name
    if labels.isna().any():
        raise ValueError("Fat percentage outside the strata")
    return labels


def wilson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def patient_table(predictions: pd.DataFrame, images: pd.DataFrame, fat: pd.DataFrame) -> pd.DataFrame:
    if set(images.patient_id) != set(predictions.patient_id):
        raise ValueError("Image and patient predictions cover different patients")
    threshold = predictions.set_index("patient_id").threshold
    images = images.assign(image_positive=images.probability.to_numpy()
                           >= threshold.loc[images.patient_id].to_numpy())
    grouped = images.groupby("patient_id")
    summary = pd.DataFrame({
        "n_images": grouped.size(),
        "image_probability_sd": grouped.probability.std(ddof=0),
        "image_probability_range": grouped.probability.max() - grouped.probability.min(),
        "image_positive_fraction": grouped.image_positive.mean(),
    })
    table = predictions.merge(summary, left_on="patient_id", right_index=True, validate="one_to_one")
    table = table.merge(fat, on="patient_id", validate="one_to_one")
    mean_check = grouped.probability.mean().loc[table.patient_id].to_numpy()
    if not np.allclose(mean_check, table.probability.to_numpy(), atol=1e-9):
        raise ValueError("Patient probability is not the mean of its calibrated images")
    table["image_agreement"] = np.where(table.prediction == 1, table.image_positive_fraction,
                                        1 - table.image_positive_fraction)
    table["error_group"] = np.select(
        [(table.label == 1) & (table.prediction == 1), (table.label == 0) & (table.prediction == 0),
         (table.label == 0) & (table.prediction == 1)], ["TP", "TN", "FP"], "FN")
    table["correct"] = table.label.eq(table.prediction)
    table["margin"] = table.probability - table.threshold
    table["stratum"] = stratum(table.fat_percent)
    return table


def bootstrap_median_difference(left, right, rng, replicates):
    if min(len(left), len(right)) < 2:
        return {"status": "too_few_patients"}
    draws = (np.median(rng.choice(left, (replicates, len(left))), axis=1)
             - np.median(rng.choice(right, (replicates, len(right))), axis=1))
    return {"delta_median": float(np.median(left) - np.median(right)),
            "ci_low": float(np.percentile(draws, 2.5)), "ci_high": float(np.percentile(draws, 97.5)),
            "status": "exploratory"}


def bootstrap_spearman(x, y, rng, replicates):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y).statistic
    values = []
    for _ in range(replicates):
        index = rng.integers(0, len(x), len(x))
        if np.unique(x[index]).size > 1 and np.unique(y[index]).size > 1:
            values.append(spearmanr(x[index], y[index]).statistic)
    return {"n": len(x), "spearman_rho": float(rho), "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)), "valid_replicates": len(values)}


def analyse(tables: dict, fat: pd.DataFrame, seed: int, replicates: int):
    rng = np.random.default_rng(seed)
    patients, strata_rows, contrasts, correlations = [], [], [], []
    for name, (folder, predictions, images) in tables.items():
        table = patient_table(predictions, images, fat).assign(model=name)
        patients.append(table)
        for label, low, high in STRATA:
            part = table[table.stratum == label]
            hits = int(part.correct.sum())
            low_ci, high_ci = wilson(hits, len(part))
            strata_rows.append({"model": name, "stratum": label, "fat_low": low, "fat_high": high,
                                "n": len(part), "correct": hits, "rate": hits / len(part),
                                "rate_kind": "specificity" if label == "negativo" else "sensitivity",
                                "wilson_low": low_ci, "wilson_high": high_ci,
                                "median_probability": float(part.probability.median()),
                                "median_image_agreement": float(part.image_agreement.median())})
        positives = table[table.label == 1]
        fn, tp = positives[~positives.correct], positives[positives.correct]
        contrasts.append({"model": name, "comparison": "FN-TP", "variable": "fat_percent",
                          "n_error": len(fn), "n_correct": len(tp),
                          **bootstrap_median_difference(fn.fat_percent.to_numpy(), tp.fat_percent.to_numpy(), rng, replicates)})
        for group_label, part in [("negativos", table[table.label == 0]), ("positivos", positives)]:
            wrong, right = part[~part.correct], part[part.correct]
            contrasts.append({"model": name, "comparison": f"error-acierto ({group_label})",
                              "variable": "image_agreement", "n_error": len(wrong), "n_correct": len(right),
                              **bootstrap_median_difference(wrong.image_agreement.to_numpy(),
                                                            right.image_agreement.to_numpy(), rng, replicates)})
        correlations.append({"model": name, "pair": "probabilidad-grasa (positivos)",
                             **bootstrap_spearman(positives.probability, positives.fat_percent, rng, replicates)})
        correlations.append({"model": name, "pair": "probabilidad-grasa (todos)",
                             **bootstrap_spearman(table.probability, table.fat_percent, rng, replicates)})
        correlations.append({"model": name, "pair": "dispersion-margen absoluto",
                             **bootstrap_spearman(table.image_probability_sd, table.margin.abs(), rng, replicates)})
    patients = pd.concat(patients, ignore_index=True)
    wrong_count = patients.groupby("patient_id").agg(
        models_wrong=("correct", lambda s: int((~s).sum())), label=("label", "first"),
        fat_percent=("fat_percent", "first"), stratum=("stratum", "first"))
    recurrent = (wrong_count.assign(bucket=pd.cut(wrong_count.models_wrong, [-1, 0, 4, 9, 15],
                                                  labels=["0", "1-4", "5-9", "10-15"]))
                 .groupby(["stratum", "bucket"], observed=False).size().rename("patients").reset_index())
    return (patients, pd.DataFrame(strata_rows), pd.DataFrame(contrasts), pd.DataFrame(correlations),
            wrong_count.reset_index(), recurrent)


def figures(patients, strata, work):
    order = [label for label, *_ in STRATA]
    matrix = strata.pivot(index="model", columns="stratum", values="rate").loc[MODELS, order]
    counts = strata.groupby("stratum").n.first().loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 8), layout="constrained")
    image = ax.imshow(matrix.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if value < .6 else "black")
    ax.set(xticks=range(len(order)), yticks=range(len(MODELS)), yticklabels=MODELS,
           title="Proporcion de pacientes bien clasificados por grado histologico")
    ax.set_xticklabels([f"{label}\n(n = {counts[label]})" for label in order])
    fig.colorbar(image, ax=ax, shrink=.6, label="Especificidad (negativo) o sensibilidad")
    fig.savefig(work / "error_rate_by_stratum.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, name in zip(axes, FOCUS):
        part = patients[patients.model == name]
        for group, marker in [("TP", "o"), ("FN", "x"), ("TN", "s"), ("FP", "^")]:
            sub = part[part.error_group == group]
            ax.scatter(sub.fat_percent, sub.margin, marker=marker, label=f"{group} ({len(sub)})", s=28, alpha=.8)
        ax.axhline(0, color="0.4", linestyle="--")
        ax.axvline(5, color="0.7", linestyle=":")
        ax.set(xlabel="Grasa histologica (%)", title=name)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Probabilidad menos umbral de la particion")
    fig.savefig(work / "margin_vs_fat.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, name in zip(axes, FOCUS):
        part = patients[patients.model == name]
        groups = ["TN", "FP", "TP", "FN"]
        for position, group in enumerate(groups, 1):
            values = part.loc[part.error_group == group, "image_agreement"]
            if len(values):
                ax.boxplot(values, positions=[position], widths=.55)
                ax.scatter(np.full(len(values), position) + np.random.default_rng(0).uniform(-.12, .12, len(values)),
                           values, s=10, alpha=.6)
        ax.set(xticks=range(1, 5), xticklabels=groups, title=name)
    axes[0].set_ylabel("Imagenes que coinciden con la decision del paciente")
    fig.savefig(work / "image_agreement_by_group.png", dpi=150)
    plt.close(fig)


def load_sources(workspace, registry, config):
    base, provenance, splits = source_runs(workspace, registry, config, "closure")
    tables = {}
    for name, (folder, predictions) in base.items():
        hashes = json.loads((folder / "artifact_hashes.json").read_text(encoding="utf-8"))
        image_path = folder / "predictions_image.csv"
        if file_sha256(image_path) != hashes[image_path.name]:
            raise ValueError(f"Invalid image prediction fingerprint for {name}")
        images = pd.read_csv(image_path)
        if len(images) != 550 or images.sample_id.duplicated().any():
            raise ValueError(f"Unexpected image predictions for {name}")
        expected = pd.read_csv(folder / "data_manifest.csv", usecols=["sample_id", "patient_id", "label"])
        expected = expected.merge(splits[["patient_id", "outer_fold"]], on="patient_id", validate="many_to_one")
        key = ["sample_id", "patient_id", "label", "outer_fold"]
        if not images[key].sort_values("sample_id").reset_index(drop=True).equals(
            expected[key].sort_values("sample_id").reset_index(drop=True)
        ):
            raise ValueError(f"Image predictions do not match the manifest and fold assignments for {name}")
        if set(images.aggregation) != set(predictions.aggregation) or set(images.calibration) != set(predictions.calibration):
            raise ValueError(f"Image and patient calibration policies differ for {name}")
        tables[name] = (folder, predictions, images)
        provenance.loc[provenance.model == name, "image_predictions_sha256"] = file_sha256(image_path)
    return tables, provenance, splits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                               cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit the reviewed analysis before execution")
    config = yaml.safe_load((ROOT / "configs/byra_plan_closure.yaml").read_text(encoding="utf-8"))
    registry_path = workspace / "experiments/registry.csv"
    tables, provenance, splits = load_sources(workspace, pd.read_csv(registry_path), config)
    manifest_path = workspace / "experiments/cache/byra_sector_v1/manifest.csv"
    if sha256(manifest_path.read_text(encoding="utf-8").encode()).hexdigest() != config["data"]["manifest_sha256_lf"]:
        raise ValueError("Cached manifest hash mismatch")
    manifest = pd.read_csv(manifest_path)
    fat = manifest[["patient_id", "fat_percent"]].drop_duplicates()
    if fat.patient_id.duplicated().any() or len(fat) != 55:
        raise ValueError("Fat percentage must be constant within each patient")
    labels = manifest.groupby("patient_id").label.first()
    if not labels.eq((fat.set_index("patient_id").fat_percent >= 5).astype(int)).all():
        raise ValueError("Binary label does not match the 5 % threshold")
    now = datetime.now(timezone(timedelta(hours=-5)))
    experiment = next_experiment_id(registry_path, today=now.date())
    while any((workspace / "experiments" / place / experiment).exists() for place in ("work", "results")):
        prefix, number = experiment.rsplit("-", 1)
        experiment = f"{prefix}-{int(number) + 1:03d}"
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
        write_json(work / "config.json", {"analysis": "errors", "seed": seed, "replicates": reps,
                                          "split_hash": split_hash(splits),
                                          "manifest_sha256_lf": config["data"]["manifest_sha256_lf"],
                                          "strata": [[name, lo if np.isfinite(lo) else None,
                                                      hi if np.isfinite(hi) else None] for name, lo, hi in STRATA],
                                          "image_vote": "calibrated image probability >= patient fold threshold",
                                          "rate_interval": "wilson_95", "difference_interval": "patient_bootstrap_95"})
        patients, strata, contrasts, correlations, wrong_count, recurrent = analyse(tables, fat, seed, reps)
        patients.to_csv(work / "patient_errors.csv", index=False)
        strata.to_csv(work / "error_by_stratum.csv", index=False)
        contrasts.to_csv(work / "error_contrasts.csv", index=False)
        correlations.to_csv(work / "correlations.csv", index=False)
        wrong_count.to_csv(work / "patient_wrong_count.csv", index=False)
        recurrent.to_csv(work / "recurrent_errors_by_stratum.csv", index=False)
        figures(patients, strata, work)
        focus = {name: {
            "strata": strata[strata.model == name].set_index("stratum")[["n", "correct", "rate", "wilson_low", "wilson_high"]].to_dict("index"),
            "fn_tp_fat": contrasts.query("model == @name and variable == 'fat_percent'").iloc[0].to_dict(),
            "median_image_agreement": float(patients.loc[patients.model == name, "image_agreement"].median()),
            "patients_with_all_images_agreeing": int((patients.loc[patients.model == name, "image_agreement"] == 1).sum()),
        } for name in FOCUS}
        metrics = {"patients": 55, "models": len(tables), "seed": seed, "replicates": reps,
                   "focus": focus, "patients_wrong_in_10_or_more_models": int((wrong_count.models_wrong >= 10).sum())}
        write_json(work / "metrics.json", metrics)
        summary = (f"## {experiment} - analisis errors\n\nFuentes: 15 alternativas plan_closure_v1 y 55 pacientes "
                   "en evaluacion interna. Errores por grado histologico (negativo < 5 %, S1 5-33 %, S2 34-66 %, "
                   "S3 >= 67 %) con intervalos de Wilson y consistencia entre las imagenes de cada paciente "
                   "(voto por imagen con el umbral de la particion). Contrastes exploratorios, sin "
                   "correccion por multiplicidad ni validacion externa.\n\n")
        for name, result in focus.items():
            by_grade = ", ".join(f"{grade}: {row['correct']}/{row['n']}"
                                 for grade, row in result["strata"].items())
            fat_ci = result["fn_tp_fat"]
            summary += f"- {name}: {by_grade}. Concordancia completa entre imagenes y decision por paciente: "
            summary += f"{result['patients_with_all_images_agreeing']}/55. "
            if fat_ci["status"] == "exploratory":
                summary += (f"Diferencia de mediana de grasa FN-TP: {fat_ci['delta_median']:.1f} pp "
                            f"(IC 95 %: {fat_ci['ci_low']:.1f} a {fat_ci['ci_high']:.1f}).")
            summary += "\n"
        summary += "\nLa concordancia con la decision por paciente no mide su acierto.\n"
        (work / "summary.md").write_text(summary, encoding="utf-8")
        write_json(work / "artifact_hashes.json", {p.name: file_sha256(p) for p in work.iterdir() if p.is_file()})
        work.rename(output)
        append_registry(registry_path, {"experiment_id": experiment, "date": now.date().isoformat(),
            "status": "completed", "family": "closure_analysis+errors", "dataset": "byra_2018",
            "config": (output / "config.json").relative_to(workspace).as_posix(), "git_commit": commit[:12],
            "split_hash": split_hash(splits), "primary_metric": "patients", "primary_value": 55,
            "artifact_dir": output.relative_to(workspace).as_posix(), "notes": "No retraining, errors by histology and image consistency"})
        append_markdown_log(workspace / "experiments/EXPERIMENT_LOG.md", summary)
        write_json(output / "run_state.json", {"state": "completed", "experiment_id": experiment})
        print(json.dumps({"experiment_id": experiment, "artifact_dir": str(output)}))
    except (Exception, KeyboardInterrupt) as error:
        folder, state = (work, "incomplete") if work.exists() else (output, "registration_incomplete")
        write_json(folder / "run_state.json", {"state": state, "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
