"""Rebuild and verify the Byra cache for the CPU reproduction without fitting a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts.run_classical_benchmark import feature_matrix, prepare_data
from scripts.run_plan_closure import read_cached_inputs, validate_config


ROOT = Path(__file__).resolve().parents[1]


def verify_source(root: Path, relative_path: str) -> None:
    raw_root = root / "datasets/raw"
    raw_path = root / relative_path
    relative = raw_path.relative_to(raw_root).as_posix()
    with (root / "datasets/expected_hashes.csv").open(encoding="utf-8-sig", newline="") as handle:
        entries = [row for row in csv.DictReader(handle) if row["relative_path"] == relative]
    if len(entries) != 1:
        raise ValueError("Expected exactly one official hash entry for Byra")
    entry = entries[0]
    digest = hashlib.new(entry["algorithm"].lower(), usedforsecurity=False)
    with raw_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["expected_hash"].lower():
        raise ValueError("Byra source differs from the official hash. Download it again.")


def prepare_lbp(root: Path) -> Path:
    source = yaml.safe_load((root / "configs/byra_benchmark.yaml").read_text(encoding="utf-8"))
    closure = yaml.safe_load((root / "configs/byra_plan_closure.yaml").read_text(encoding="utf-8"))
    validate_config(closure)
    cache = root / "experiments/cache/byra_sector_v1"

    verify_source(root, source["data"]["mat_path"])
    if cache.exists():
        read_cached_inputs(closure, "lbp", cache)
        return cache

    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent, prefix="byra-prepare-") as temp:
        staging = Path(temp) / cache.name
        images, masks, _, _ = prepare_data(source, root=root, cache=staging)
        feature_matrix("lbp", images, masks, source, cache=staging)
        read_cached_inputs(closure, "lbp", staging)
        staging.rename(cache)
    return cache


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare_lbp(ROOT)
    print("Verified Byra cache: 55 patients, 550 images, frozen outer split and LBP features.")


if __name__ == "__main__":
    main()
