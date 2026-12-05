from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import yaml

from nafld_benchmark.external import audit_external_cohort
from nafld_benchmark.tracking import git_revision, write_json


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cohort-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    audit = audit_external_cohort(
        args.manifest,
        args.cohort_root,
        config,
        ROOT / "experiments/results/EXP-20260619-018/data_manifest.csv",
    )
    commit, status = git_revision()
    lock = {
        "status": "locked_before_inference",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "manifest_sha256": audit.manifest_sha256,
        "n_patients": audit.n_patients,
        "n_images": audit.n_images,
        "class_counts": audit.class_counts,
        "git_commit": commit,
        "git_status_at_lock": status,
    }
    output = Path(args.output)
    write_json(output, lock)
    audit.manifest.to_csv(
        output.with_name("audited_manifest.csv"), index=False, lineterminator="\n"
    )
    print(f"cohort_lock={output}")
    print(f"manifest_sha256={audit.manifest_sha256}")


if __name__ == "__main__":
    main()
