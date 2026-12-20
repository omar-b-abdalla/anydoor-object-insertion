"""Print all ablation runs as a formatted markdown table.

Reads outputs/*/results.csv and emits a table matching Table 2 in the
paper. Useful for quick copy-paste into notes or a GitHub comment.

Usage:
    python -m our_code.figures.results_to_markdown
    python -m our_code.figures.results_to_markdown --metric dino
    python -m our_code.figures.results_to_markdown --delta  # show delta vs baseline
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional

AXES = ["occlusion", "viewpoint", "geometric", "lighting", "fine-detail"]
RUN_ORDER = [
    "baseline_v1",
    "wavelet_v1",
    "p5_only_v1",
    "p4_light_v1",
    "ablation_p5p6",
    "p4_light_plus_p5_v1",
    "p456_combined_v1",
    "p2_lora_viewpoint_v1",
    "p5_p2_stack_v1",
]


def load_run(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def axis_mean(rows: List[Dict[str, str]], axis: Optional[str], metric: str) -> float:
    vals = []
    for r in rows:
        if axis is not None and r.get("difficulty_axis") != axis:
            continue
        try:
            vals.append(float(r[metric]))
        except (KeyError, ValueError):
            pass
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def collect_runs(outputs_dir: str, metric: str) -> Dict[str, Dict[str, float]]:
    results = {}
    for run in os.listdir(outputs_dir):
        csv_path = os.path.join(outputs_dir, run, "results.csv")
        if not os.path.isfile(csv_path):
            continue
        rows = load_run(csv_path)
        results[run] = {
            "overall": axis_mean(rows, None, metric),
            **{ax: axis_mean(rows, ax, metric) for ax in AXES},
        }
    return results


def format_cell(val: float, baseline: float, show_delta: bool) -> str:
    if val != val:  # nan
        return "—"
    if show_delta:
        d = val - baseline
        return f"{d:+.3f}"
    return f"{val:.3f}"


def print_table(outputs_dir: str, metric: str, show_delta: bool):
    data = collect_runs(outputs_dir, metric)
    if not data:
        print(f"No results.csv files found under {outputs_dir}", file=sys.stderr)
        sys.exit(1)

    col_names = ["Run", "Overall"] + [ax.capitalize() for ax in AXES]
    header = "| " + " | ".join(col_names) + " |"
    sep = "| " + " | ".join(["---"] * len(col_names)) + " |"
    print(f"\n**Metric: {metric.upper()}{'  (Δ vs baseline)' if show_delta else ''}**\n")
    print(header)
    print(sep)

    baseline_row = data.get("baseline_v1", {})

    ordered = [r for r in RUN_ORDER if r in data]
    ordered += [r for r in sorted(data) if r not in ordered]

    for run in ordered:
        row = data[run]
        cells = [run]
        for key in ["overall"] + AXES:
            val = row.get(key, float("nan"))
            base = baseline_row.get(key, float("nan"))
            cells.append(format_cell(val, base, show_delta and run != "baseline_v1"))
        print("| " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description="Print ablation results as a markdown table.")
    p.add_argument(
        "--outputs_dir",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "outputs"),
        help="Path to the outputs/ directory (default: repo root outputs/).",
    )
    p.add_argument("--metric", default="iht",
                   choices=["iht", "dino", "clip", "lpips", "harm"],
                   help="Metric column to tabulate (default: iht).")
    p.add_argument("--delta", action="store_true",
                   help="Show delta vs baseline_v1 instead of raw values.")
    args = p.parse_args()

    outputs_dir = os.path.abspath(args.outputs_dir)
    print_table(outputs_dir, args.metric, args.delta)


if __name__ == "__main__":
    main()
