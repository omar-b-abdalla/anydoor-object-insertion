"""Build Figure 3 — per-case IHT delta scatter for stack vs single-flag.

Reads baseline_v1, p5_only_v1, p2_lora_viewpoint_v1, and p5_p2_stack_v1
results.csvs. For each of the 100 cases:
    delta_p5    = iht_p5    - iht_baseline
    delta_p2    = iht_p2    - iht_baseline
    delta_stack = iht_stack - iht_baseline
    x = max(delta_p5, delta_p2)
    y = delta_stack
Plot with diagonal y=x and ±0.005 saturation band. Color by axis.
Annotates synergy / saturation / destructive case counts.

Run from project root:
    python our_code/figures/build_figure3.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper/figures/figure3_scatter.png"

AXIS_COLORS = {
    "occlusion": "#d62728",
    "viewpoint": "#1f77b4",
    "geometric": "#2ca02c",
    "lighting": "#ff7f0e",
    "fine_detail": "#9467bd",
}


def load_iht(run: str) -> pd.DataFrame:
    df = pd.read_csv(REPO / f"outputs/{run}/results.csv")
    return df.set_index("case_id")


def main():
    base = load_iht("baseline_v1")
    p5 = load_iht("p5_only_v1")
    p2 = load_iht("p2_lora_viewpoint_v1")
    stk = load_iht("p5_p2_stack_v1")

    common = base.index
    for other in (p5, p2, stk):
        common = common.intersection(other.index)
    if len(common) != 100:
        raise RuntimeError(f"expected 100 common cases; got {len(common)}")

    d_p5 = (p5.loc[common, "iht"] - base.loc[common, "iht"]).values
    d_p2 = (p2.loc[common, "iht"] - base.loc[common, "iht"]).values
    d_stack = (stk.loc[common, "iht"] - base.loc[common, "iht"]).values
    x = np.maximum(d_p5, d_p2)
    y = d_stack
    axes_per_case = base.loc[common, "difficulty_axis"].values

    fig, ax = plt.subplots(figsize=(7, 6))
    for axis_name, color in AXIS_COLORS.items():
        m = axes_per_case == axis_name
        ax.scatter(
            x[m], y[m], c=color, label=axis_name, s=28, alpha=0.8, edgecolors="none"
        )

    lo = float(min(x.min(), y.min())) - 0.02
    hi = float(max(x.max(), y.max())) + 0.02
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.7, label="additive (y=x)")
    ax.fill_between(
        [lo, hi],
        [lo - 0.005, hi - 0.005],
        [lo + 0.005, hi + 0.005],
        color="grey",
        alpha=0.15,
        label="saturation +/- 0.005",
    )
    ax.axhline(0, color="grey", linewidth=0.4)
    ax.axvline(0, color="grey", linewidth=0.4)

    # Round (y - x) to 4 decimals before classification to match the
    # 4-dp precision at which results.csv stores IHT values. Without this
    # rounding, viewpoint_003 (diff exactly -0.005000 at CSV precision)
    # falls into destructive due to FP arithmetic noise (-0.0050000...4),
    # giving 26/10/64 instead of the documented 26/11/63 split.
    diff = np.round(y - x, 4)
    n_synergy = int((diff > 0.005).sum())
    n_satur = int(((diff >= -0.005) & (diff <= 0.005)).sum())
    n_destr = int((diff < -0.005).sum())

    ax.text(
        0.02,
        0.98,
        f"synergy:     {n_synergy}\nsaturation:  {n_satur}\ndestructive: {n_destr}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85),
    )

    ax.set_xlabel("max(delta IHT P5-only, delta IHT P2-only)")
    ax.set_ylabel("delta IHT P5+P2 stack")
    ax.set_title(
        "Figure 3 placeholder: per-case stacking outcome vs best single intervention\n"
        f"(n={len(common)}, single seed, deltas vs baseline_v1)",
        fontsize=10,
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"wrote {OUT}\n"
        f"  synergy={n_synergy} saturation={n_satur} destructive={n_destr}"
    )


if __name__ == "__main__":
    main()
