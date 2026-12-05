from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    run([str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest", "-q"])
    registry = pd.read_csv(ROOT / "experiments/registry.csv")
    if registry["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment IDs in registry")
    missing = []
    for row in registry.loc[registry["status"] == "completed"].itertuples():
        if row.artifact_dir == "none":
            continue
        artifact = ROOT / str(row.artifact_dir)
        if not artifact.is_dir():
            missing.append(str(row.experiment_id))
    if missing:
        raise FileNotFoundError(f"Completed experiments without artifact directory: {missing}")

    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    forbidden = [
        path for path in tracked
        if path.startswith("datasets/raw/")
        or path.startswith("experiments/cache/")
        or path.endswith(".pt")
        or path.endswith(".pth")
    ]
    if forbidden:
        raise ValueError(f"Forbidden raw/checkpoint files tracked by Git: {forbidden[:10]}")
    locks = []
    for path in sorted((ROOT / "experiments/frozen_models").glob("*/model_lock.json")):
        lock = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = ROOT / lock["checkpoint_path"]
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        locks.append(lock["frozen_model_id"])
    print(
        json.dumps(
            {
                "status": "verified",
                "experiments": len(registry),
                "completed": int((registry["status"] == "completed").sum()),
                "frozen_models": locks,
                "tracked_files": len(tracked),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
