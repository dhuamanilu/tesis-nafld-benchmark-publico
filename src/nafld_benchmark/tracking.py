from __future__ import annotations

import json
import csv
import platform
import subprocess
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    digest = sha256()
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(json.dumps(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def git_revision(root: str | Path | None = None) -> tuple[str, str]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--short"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    return commit, status


def environment_snapshot(root: str | Path | None = None) -> dict[str, Any]:
    import cv2
    import radiomics
    import scipy
    import sklearn
    import skimage
    import torch
    import torchvision
    import timm
    import xgboost

    commit, status = git_revision(root)
    return {
        "created_on": date.today().isoformat(),
        "git_commit": commit,
        "git_status_at_start": status,
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cpu": platform.processor(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "scikit_image": skimage.__version__,
            "opencv": cv2.__version__,
            "xgboost": xgboost.__version__,
            "pyradiomics": radiomics.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
        },
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def next_experiment_id(registry_path: str | Path, today: date | None = None) -> str:
    today = (today or date.today()).strftime("%Y%m%d")
    registry_path = Path(registry_path)
    registry = pd.read_csv(registry_path)
    prefix = f"EXP-{today}-"
    used = [
        int(value.rsplit("-", 1)[1])
        for value in registry["experiment_id"].astype(str)
        if value.startswith(prefix)
    ]
    return f"{prefix}{max(used, default=0) + 1:03d}"


def append_registry(registry_path: str | Path, row: dict[str, Any]) -> None:
    registry_path = Path(registry_path)
    experiment_ids = set(pd.read_csv(registry_path, usecols=["experiment_id"])["experiment_id"])
    if row["experiment_id"] in experiment_ids:
        raise ValueError(f"Experiment already registered: {row['experiment_id']}")
    with registry_path.open("r", encoding="utf-8", newline="") as handle:
        columns = next(csv.reader(handle))
    missing = set(columns) - set(row)
    unexpected = set(row) - set(columns)
    if missing or unexpected:
        raise ValueError(f"Registry row schema mismatch; missing={missing}, unexpected={unexpected}")
    with registry_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writerow(row)


def append_markdown_log(path: str | Path, text: str) -> None:
    path = Path(path)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n" + text.rstrip() + "\n")
