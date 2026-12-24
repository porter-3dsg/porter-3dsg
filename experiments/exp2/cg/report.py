"""Aggregate on actual byte breakpoints, normalized by pooled Keep-All."""

import csv

import numpy as np

from . import CHECKPOINTS, POLICIES
from .plot import plot_waterfall


def aggregate(curves, targets):
    tasks = [curves[key] for key in sorted(curves)]
    keep_all = np.mean([task["porter_dynamic"].recall[0] for task in tasks])
    if keep_all <= 0:
        raise ValueError("Keep-All mRecall@3 must be positive.")
    values, auc = {}, {}
    for policy in POLICIES:
        runs = (
            [f"random_seed_{s}" for s in range(5)] if policy == "random" else [policy]
        )
        seeds = np.stack(
            [
                np.mean([t[run].sample(targets) for t in tasks], axis=0) / keep_all
                for run in runs
            ]
        )
        values[policy] = seeds.mean(axis=0)
        auc[policy] = np.mean([t[run].area() for run in runs for t in tasks]) / keep_all
        if policy == "random":
            random_std = seeds.std(axis=0, ddof=1)
    return keep_all, values, auc, random_std


def report(curves, output):
    targets = np.arange(5001) / 5000
    keep_all, values, auc, random_std = aggregate(curves, targets)
    print(f"Keep-All mRecall@3: {keep_all:.8f} across {len(curves)} tasks")
    with (output / "curves.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["payload_bytes_offloaded_percent", *POLICIES, "random_std"])
        writer.writerows(100 * np.column_stack([targets, *values.values(), random_std]))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["policy", *(f"{x:.0%}" for x in CHECKPOINTS), "nAUC (%)"]
        writer.writerow(columns)
        print(f"{'policy':35}", *(f"{s:>8}" for s in columns[1:]))
        for policy in POLICIES:
            scores = (
                100
                * np.r_[
                    values[policy][np.searchsorted(targets, CHECKPOINTS)], auc[policy]
                ]
            )
            writer.writerow([policy, *scores])
            print(f"{policy:35}", *(f"{s:8.2f}" for s in scores))
    plot_waterfall(output / "fig2", targets, values)
