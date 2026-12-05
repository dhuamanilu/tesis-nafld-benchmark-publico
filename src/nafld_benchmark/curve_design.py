from __future__ import annotations

import numpy as np
import pandas as pd


def make_learning_subsets(splits, fractions, repeats, seed, minimum=3):
    if sorted(set(fractions)) != list(fractions) or any(not 0 < f <= 1 for f in fractions) or repeats < 1:
        raise ValueError("Invalid learning curve design")
    rows = []
    for outer in sorted(splits.outer_fold.unique()):
        training = splits.loc[splits.outer_fold != outer].sort_values("patient_id")
        groups = [training.loc[training.label == label, "patient_id"].to_numpy() for label in [0, 1]]
        capacity = np.array([len(group) for group in groups])
        if min(capacity) < minimum:
            raise ValueError("Too few development patients per class")
        for repeat in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([seed, repeat, int(outer)]))
            order = [rng.permutation(group) for group in groups]
            used = np.full(2, minimum)
            for fraction in fractions:
                goal = max(2 * minimum, int(np.floor(capacity.sum() * fraction + .5)))
                while used.sum() < goal:
                    deficit = np.where(used < capacity, fraction * capacity - used, -np.inf)
                    used[int(np.argmax(deficit))] += 1
                for label, (group, count) in enumerate(zip(order, used)):
                    rows += [{"outer_fold": outer, "repetition": repeat, "fraction": fraction,
                              "patient_id": pid, "label": label} for pid in group[:count]]
    return pd.DataFrame(rows)
