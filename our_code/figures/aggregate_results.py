"""Per-axis metric aggregation for StressDoor benchmark runs.

Reads one or more results.csv files and prints mean ± std for each
difficulty axis.

Usage:
    # single run
    python -m our_code.figures.aggregate_results outputs/baseline_v1/results.csv

    # compare all runs at once
    python -m our_code.figures.aggregate_results outputs/
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List

AXES = ["occlusion", "viewpoint", "geometric", "lighting", "fine-detail"]
METRICS = ["iht", "dino", "harm", "clip", "lpips"]


def load_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def axis_stats(rows: List[Dict[str, str]], metric: str = "iht"):
    """Return {axis: (mean, std, n)} for the given metric."""
    buckets: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        ax = r.get("difficulty_axis", "unknown")
        try:
            buckets[ax].append(float(r[metric]))
        except (KeyError, ValueError):
            pass

    out = {}
    for ax in AXES:
        vals = buckets.get(ax, [])
        if not vals:
            out[ax] = (float("nan"), float("nan"), 0)
            continue
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = variance ** 0.5
        out[ax] = (mean, std, len(vals))
    # overall
    all_vals = [v for vs in buckets.values() for v in vs]
    if all_vals:
        mean = sum(all_vals) / len(all_vals)
        std = (sum((v - mean) ** 2 for v in all_vals) / len(all_vals)) ** 0.5
        out["overall"] = (mean, std, len(all_vals))
    return out


def find_csvs(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    found = []
    for root, _, files in os.walk(path):
        for f in files:
            if f == "results.csv":
                found.append(os.path.join(root, f))
    return sorted(found)


def print_summary(csv_path: str, metric: str = "iht"):
    rows = load_csv(csv_path)
    stats = axis_stats(rows, metric)
    run_name = os.path.basename(os.path.dirname(csv_path))
    print(f"\n=== {run_name} ({metric.upper()}) ===")
    print(f"{'axis':<14}  {'mean':>7}  {'std':>7}  {'n':>4}")
    print("-" * 38)
    for ax in AXES + ["overall"]:
        if ax not in stats:
            continue
        mean, std, n = stats[ax]
        print(f"{ax:<14}  {mean:7.4f}  {std:7.4f}  {n:4d}")


def main():
    p = argparse.ArgumentParser(description="Per-axis metric aggregation for StressDoor runs.")
    p.add_argument("path", help="Path to results.csv or an outputs/ directory.")
    p.add_argument("--metric", default="iht", choices=METRICS,
                   help="Which metric column to aggregate (default: iht).")
    args = p.parse_args()

    csvs = find_csvs(args.path)
    if not csvs:
        print(f"No results.csv found under {args.path}", file=sys.stderr)
        sys.exit(1)

    for csv_path in csvs:
        print_summary(csv_path, metric=args.metric)


if __name__ == "__main__":
    main()
