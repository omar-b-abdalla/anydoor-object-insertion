"""Build Figure 4 — lighting_002 stack fingerprint case as a 1x2 strip.

Composites two PNGs side-by-side: baseline (grey-and-white sloth
plushie already inserted into desk scene at moderate quality) ->
P2 + P5 stack (same plushie, more saturated grey, crisper eye-mask
markings, more defined white belly).

Case selected from the V1 candidate gallery for clear visual
verifiability of the stack improvement at full resolution. Layout
is 2-panel (not 3-panel) because P2-only on lighting_002 produces
only a +0.010 IHT delta that is visually indistinguishable from
baseline; including a near-duplicate middle panel would weaken
the figure. The C9 sub-perceptual finding for P2-only is documented
in text and in paper/figures/candidates/, not in this figure.

Numbers read from results.csv at runtime to stay faithful to the
empirical record. Expected: baseline IHT 0.578, stack IHT 0.655,
delta +0.077.

Run from project root:
    python our_code/figures/build_figure4.py
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper/figures/figure4_fingerprint.png"
CASE = "lighting_002"

PANELS = [
    ("baseline_v1",    "baseline"),
    ("p5_p2_stack_v1", "P2 + P5 stack"),
]
PANEL_W, PANEL_H = 500, 333
LABEL_H = 56
GAP = 8


def iht_for(run: str) -> float:
    df = pd.read_csv(REPO / f"outputs/{run}/results.csv")
    row = df[df["case_id"] == CASE]
    if row.empty:
        raise RuntimeError(f"{CASE} missing from outputs/{run}/results.csv")
    return float(row.iloc[0]["iht"])


def load_panel(run: str) -> Image.Image:
    p = REPO / f"outputs/{run}/images/{CASE}.png"
    img = Image.open(p).convert("RGB")
    return img.resize((PANEL_W, PANEL_H), Image.LANCZOS)


def main():
    font = None
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 16)
            break
    if font is None:
        font = ImageFont.load_default()

    n = len(PANELS)
    total_w = n * PANEL_W + (n - 1) * GAP
    total_h = PANEL_H + LABEL_H
    canvas = Image.new("RGB", (total_w, total_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, (run, label) in enumerate(PANELS):
        img = load_panel(run)
        x = i * (PANEL_W + GAP)
        canvas.paste(img, (x, 0))
        iht = iht_for(run)
        draw.text((x + 8, PANEL_H + 4), label, fill="black", font=font)
        draw.text((x + 8, PANEL_H + 26), f"IHT={iht:.3f}", fill="black", font=font)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, "PNG")
    print(f"wrote {OUT} ({total_w}x{total_h})")
    for run, label in PANELS:
        print(f"  {label} {run} IHT={iht_for(run):.4f}")


if __name__ == "__main__":
    main()
