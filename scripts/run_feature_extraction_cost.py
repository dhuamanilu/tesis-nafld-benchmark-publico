"""Measure per-image feature extraction time on the cache used by plan_closure_v1.

The run also recomputes every feature vector and checks it against the cached
values, so the timing refers to the same extractors that fed the 15 models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from nafld_benchmark.features import extract_hog, extract_lbp, extract_radiomics
from nafld_benchmark.tracking import append_markdown_log, append_registry, environment_snapshot, file_sha256, git_revision, next_experiment_id, write_json
if __package__:
    from .run_plan_closure import ROOT, require_committed_code
else:
    from run_plan_closure import ROOT, require_committed_code

CACHE = "experiments/cache/byra_sector_v1"


def extractors(root: Path) -> dict:
    radiomics_config = root / "configs/radiomics_byra.yaml"
    return {
        "lbp": lambda image, mask: extract_lbp(image, mask),
        "hog": lambda image, mask: extract_hog(image, mask),
        "radiomics": lambda image, mask: extract_radiomics(image, mask, radiomics_config),
    }


def measure(images: np.ndarray, masks: np.ndarray, cached: dict, functions: dict) -> tuple[pd.DataFrame, dict]:
    rows, identity = [], {}
    for family, function in functions.items():
        function(images[0], masks[0])  # warm-up, not timed
        durations, values = [], []
        for image, mask in zip(images, masks):
            started = time.perf_counter()
            vector, _ = function(image, mask)
            durations.append(time.perf_counter() - started)
            values.append(np.asarray(vector, dtype=float))
        values = np.vstack(values)
        reference = np.asarray(cached[family]["values"], dtype=float)
        same_shape = values.shape == reference.shape
        identity[family] = {
            "shape": list(values.shape),
            "cached_shape": list(reference.shape),
            "allclose": bool(same_shape and np.allclose(values, reference, rtol=1e-6, atol=1e-8, equal_nan=True)),
            "max_abs_difference": float(np.nanmax(np.abs(values - reference))) if same_shape else None,
        }
        ms = np.asarray(durations) * 1000
        rows.append({"family": family, "images_measured": len(ms), "features": values.shape[1],
                     "latency_image_ms_median": float(np.median(ms)), "latency_image_ms_p95": float(np.percentile(ms, 95)),
                     "latency_image_ms_mean": float(ms.mean()), "total_seconds": float(ms.sum() / 1000)})
    frame = pd.DataFrame(rows)
    combined = frame.set_index("family")
    rows.append({"family": "combined_sum_of_medians", "images_measured": len(images),
                 "features": int(combined.features.sum()),
                 "latency_image_ms_median": float(combined.latency_image_ms_median.sum()),
                 "latency_image_ms_p95": None, "latency_image_ms_mean": float(combined.latency_image_ms_mean.sum()),
                 "total_seconds": float(combined.total_seconds.sum())})
    return pd.DataFrame(rows), identity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print("Dry run. No cache reads or timing.")
        return
    require_committed_code(ROOT)
    workspace = args.workspace.resolve()
    cache = workspace / CACHE
    arrays = np.load(cache / "preprocessed.npz", allow_pickle=False)
    images, masks = arrays["images"], arrays["masks"]
    cached = {family: joblib.load(cache / f"features_{family}.joblib") for family in ["lbp", "hog", "radiomics"]}
    ledger_path = workspace / "experiments/registry.csv"
    now = datetime.now(timezone(timedelta(hours=-5)))
    eid = next_experiment_id(ledger_path, now.date())
    out = workspace / "experiments/results" / eid
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started = time.perf_counter()
    env = environment_snapshot(ROOT)
    write_json(out / "config.json", {"cache": CACHE, "images": int(len(images)), "warm_up_images": 1,
               "radiomics_config": "configs/radiomics_byra.yaml",
               "cache_hashes": {p.name: file_sha256(p) for p in sorted(cache.glob("*")) if p.suffix in {".npz", ".joblib"}}})
    costs, identity = measure(images, masks, cached, extractors(ROOT))
    costs.to_csv(out / "feature_extraction_cost.csv", index=False, lineterminator="\n")
    write_json(out / "cache_identity.json", identity)
    env["runtime_seconds"] = time.perf_counter() - started
    write_json(out / "environment.json", env)
    lines = [f"## {eid}: feature extraction cost on byra_sector_v1", "",
             f"{len(images)} images, one untimed warm-up per family, CPU.", "",
             "| Family | Median ms | p95 ms | Matches cache |", "| --- | --- | --- | --- |"]
    for _, row in costs.iterrows():
        match = identity.get(row.family, {}).get("allclose", "")
        p95 = "" if pd.isna(row.latency_image_ms_p95) else f"{row.latency_image_ms_p95:.1f}"
        lines.append(f"| {row.family} | {row.latency_image_ms_median:.1f} | {p95} | {match} |")
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    commit = git_revision(ROOT)[0]
    append_registry(ledger_path, {"experiment_id": eid, "date": now.date().isoformat(), "status": "completed",
        "family": "closure_feature_extraction_cost", "dataset": "byra_2018",
        "config": (out / "config.json").relative_to(workspace).as_posix(), "git_commit": commit[:12],
        "split_hash": "", "primary_metric": "lbp_latency_image_ms_median",
        "primary_value": float(costs.set_index("family").latency_image_ms_median["lbp"]),
        "artifact_dir": out.relative_to(workspace).as_posix(),
        "notes": "Per-image LBP, HOG and radiomics extraction time on the plan_closure_v1 cache, with cache identity check"})
    append_markdown_log(workspace / "experiments/EXPERIMENT_LOG.md", summary)
    write_json(out / "run_state.json", {"state": "completed", "experiment_id": eid})
    print(json.dumps({"experiment_id": eid, "identity": identity}, indent=1))
    print(costs.to_string(index=False))


if __name__ == "__main__":
    main()
