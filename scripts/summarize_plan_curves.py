from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nafld_benchmark.tracking import file_sha256
from run_plan_analysis import MODELS


FRACTIONS = [.2, .4, .6, .8, 1.]


def load_complete_curves(workspace):
    ledger = pd.read_csv(workspace / "experiments/registry.csv")
    families = {f"closure_curve+{name}": name for name in MODELS}
    selected = ledger[ledger.family.isin(families)]
    if set(selected.family) != set(families) or len(selected) != len(families) or not selected.status.eq("completed").all():
        raise ValueError("Expected one completed curve per model")
    designs, splits, rows = set(), set(), []
    for item in selected.itertuples():
        folder = (workspace / item.artifact_dir).resolve()
        folder.relative_to(workspace / "experiments/results")
        state = json.loads((folder / "run_state.json").read_text(encoding="utf-8"))
        if state != {"experiment_id": item.experiment_id, "state": "completed"}:
            raise ValueError(f"Incorrect curve state for {item.family}")
        hashes = json.loads((folder / "artifact_hashes.json").read_text(encoding="utf-8"))
        for name in ("pooled_by_scenario.csv", "learning_subsets.csv", "splits.csv"):
            if file_sha256(folder / name) != hashes[name]:
                raise ValueError(f"Curve input changed: {item.experiment_id}/{name}")
        designs.add(hashes["learning_subsets.csv"])
        splits.add(item.split_hash)
        table = pd.read_csv(folder / "pooled_by_scenario.csv")
        if (len(table) != 25 or table.duplicated(["fraction", "repetition"]).any()
                or sorted(table.fraction.unique()) != FRACTIONS or set(table.repetition) != set(range(5))
                or not table.evaluation_patients.eq(55).all() or not table.auroc.between(0, 1).all()):
            raise ValueError(f"Invalid curve scenarios for {item.family}")
        rows.append(table.assign(model=families[item.family], experiment_id=item.experiment_id))
    if len(designs) != 1 or len(splits) != 1:
        raise ValueError("Curves did not share the same patient design or test splits")
    return pd.concat(rows, ignore_index=True), designs.pop(), splits.pop()


def render_panel(table, names, output, layout):
    fig, axes = plt.subplots(*layout, figsize=(11, 2.65 * layout[0]), layout="constrained")
    for name, ax in zip(names, axes.flat):
        section = table[table.model.eq(name)]
        for _, draws in section.groupby("repetition", sort=True):
            draws = draws.sort_values("fraction")
            ax.plot(draws.fraction, draws.auroc, color="#487a92", alpha=.3, linewidth=1)
        mean = section.groupby("fraction").auroc.mean()
        ax.plot(mean.index, mean.values, color="#163e71", marker="o")
        ax.set(title=name.replace("+", " + "), ylim=(0, 1),
               xticks=FRACTIONS, xticklabels=["20", "40", "60", "80", "100"])
    fig.supxlabel("Pacientes de desarrollo (%)")
    fig.supylabel("AUROC por paciente")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table, design, split = load_complete_curves(args.workspace.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.output / "learning_curves_375_scenarios.csv", index=False)
    summary = (table.groupby(["model", "fraction"]).auroc
               .agg(["count", "mean", "std", "min", "max"]).reset_index())
    summary.to_csv(args.output / "learning_curves_auroc_summary.csv", index=False)
    render_panel(table, MODELS[:12], args.output / "learning_curves_classical.png", (4, 3))
    render_panel(table, MODELS[12:], args.output / "learning_curves_deep.png", (1, 3))
    (args.output / "learning_subsets_integrity.json").write_text(
        json.dumps({"scenarios": len(table), "model_count": len(MODELS), "design_sha256": design,
                    "split_hash": split}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
