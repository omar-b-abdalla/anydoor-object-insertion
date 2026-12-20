"""Build candidate fingerprint gallery for visual selection.

Renders 10 (case, intervention) pairs as side-by-side comparison
images: reference object | baseline render | intervention render,
with a caption strip showing case_id, axis, ref class, baseline IHT,
intervention IHT, delta IHT.

Also generates a contact-sheet index.png with all 10 candidates
thumbnailed in a 5x2 grid for fast browsing.

The 10 candidates are hardcoded below (deterministic, not re-derived
from filter at runtime). Filter that produced them was:
    baseline_iht >= 0.45 AND delta_iht >= 0.07
plus an explicit override for occlusion_012 (P4-light), the only
visually-verified C5 win from D3.

Run from project root:
    python our_code/figures/build_candidate_gallery.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "paper/figures/candidates"
JSONL = REPO / "our_code/benchmark/stressdoor.jsonl"

# Hardcoded candidate list (post-filter + override).
# Format: (case_id, intervention_run_dir, intervention_label_short)
CANDIDATES: list[tuple[str, str, str]] = [
    ("geometric_015",   "p5_p2_stack_v1",        "stack"),
    ("fine_detail_020", "p5_p2_stack_v1",        "stack"),
    ("lighting_006",    "p5_p2_stack_v1",        "stack"),
    ("lighting_002",    "p5_p2_stack_v1",        "stack"),
    ("lighting_009",    "p5_p2_stack_v1",        "stack"),
    ("lighting_009",    "p2_lora_viewpoint_v1",  "p2"),
    ("viewpoint_002",   "p2_lora_viewpoint_v1",  "p2"),
    ("geometric_002",   "p4_light_v1",           "p4_light"),
    ("viewpoint_010",   "p4_light_v1",           "p4_light"),
    ("occlusion_012",   "p4_light_v1",           "p4_light"),  # override
]

# Layout constants for comparison images
REF_W, REF_H = 250, 333
RENDER_W, RENDER_H = 500, 333
GAP = 15
CAPTION_H = 50

# Layout constants for contact sheet
THUMB_W, THUMB_H = 300, 90      # comparison image fits at 3.34:1 aspect
CELL_W = 300
CELL_H = 90 + 60                # thumbnail + 2-line label
CELL_GAP = 15
OUTER_MARGIN = 20
GRID_COLS = 5
GRID_ROWS = 2


def pick_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def load_case_index() -> dict[str, dict]:
    """Map case_id -> {ref_path, ref_class, axis, target_box}."""
    out = {}
    with open(JSONL) as f:
        for line in f:
            e = json.loads(line)
            parts = e["reference_object_path"].split("/")
            ref_class = parts[3] if len(parts) > 3 else "?"
            out[e["case_id"]] = {
                "ref_path": REPO / e["reference_object_path"],
                "ref_class": ref_class,
                "axis": e["difficulty_axis"],
                "target_box": e["target_box"],
            }
    return out


def iht_for(run: str, case_id: str) -> float:
    df = pd.read_csv(REPO / f"outputs/{run}/results.csv")
    row = df[df["case_id"] == case_id]
    if row.empty:
        raise RuntimeError(f"{case_id} missing from outputs/{run}/results.csv")
    return float(row.iloc[0]["iht"])


def fit_letterbox(img: Image.Image, target_w: int, target_h: int,
                  bg: str = "white") -> Image.Image:
    """Resize img to fit inside (target_w, target_h) preserving aspect, with
    white letterbox padding. Used for variable-size reference photos.
    """
    src_w, src_h = img.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), bg)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def build_comparison(case_id: str, run: str, label: str,
                     case_info: dict) -> tuple[Image.Image, dict]:
    ref_path = case_info["ref_path"]
    base_path = REPO / f"outputs/baseline_v1/images/{case_id}.png"
    run_path = REPO / f"outputs/{run}/images/{case_id}.png"
    for p in (ref_path, base_path, run_path):
        if not p.exists():
            raise FileNotFoundError(f"missing: {p}")

    ref_img = fit_letterbox(Image.open(ref_path).convert("RGB"), REF_W, REF_H)
    base_img = Image.open(base_path).convert("RGB").resize(
        (RENDER_W, RENDER_H), Image.LANCZOS
    )
    run_img = Image.open(run_path).convert("RGB").resize(
        (RENDER_W, RENDER_H), Image.LANCZOS
    )

    base_iht = iht_for("baseline_v1", case_id)
    run_iht = iht_for(run, case_id)
    delta = run_iht - base_iht

    total_w = REF_W + GAP + RENDER_W + GAP + RENDER_W
    total_h = REF_H + CAPTION_H
    canvas = Image.new("RGB", (total_w, total_h), "white")
    canvas.paste(ref_img, (0, 0))
    canvas.paste(base_img, (REF_W + GAP, 0))
    canvas.paste(run_img, (REF_W + GAP + RENDER_W + GAP, 0))

    # Sub-panel labels above each panel? No, keep it simple: caption at bottom.
    draw = ImageDraw.Draw(canvas)
    font_lg = pick_font(16)
    font_sm = pick_font(13)
    cap_y = REF_H + 8
    draw.text(
        (10, cap_y),
        f"{case_id} | axis={case_info['axis']} | ref={case_info['ref_class']}",
        fill="black",
        font=font_lg,
    )
    draw.text(
        (10, cap_y + 22),
        f"intervention={label} | base IHT={base_iht:.4f} | "
        f"{label} IHT={run_iht:.4f} | delta={delta:+.4f}",
        fill="black",
        font=font_sm,
    )
    return canvas, {
        "case_id": case_id,
        "intervention": label,
        "axis": case_info["axis"],
        "ref_class": case_info["ref_class"],
        "base_iht": base_iht,
        "run_iht": run_iht,
        "delta": delta,
    }


def build_contact_sheet(comparisons: list[tuple[Image.Image, dict]]
                        ) -> Image.Image:
    n = len(comparisons)
    sheet_w = OUTER_MARGIN * 2 + GRID_COLS * CELL_W + (GRID_COLS - 1) * CELL_GAP
    sheet_h = OUTER_MARGIN * 2 + GRID_ROWS * CELL_H + (GRID_ROWS - 1) * CELL_GAP
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    font_lbl = pick_font(11)

    for i, (img, meta) in enumerate(comparisons):
        col = i % GRID_COLS
        row = i // GRID_COLS
        cell_x = OUTER_MARGIN + col * (CELL_W + CELL_GAP)
        cell_y = OUTER_MARGIN + row * (CELL_H + CELL_GAP)

        # Thumbnail: shrink the full comparison to THUMB_W x THUMB_H
        thumb = img.resize((THUMB_W, THUMB_H), Image.LANCZOS)
        sheet.paste(thumb, (cell_x, cell_y))

        # Label below the thumbnail (~60 px)
        lbl_y = cell_y + THUMB_H + 6
        line1 = f"{meta['case_id']} | {meta['intervention']} | "\
                f"d{meta['delta']:+.3f}"
        line2 = f"ref={meta['ref_class']} axis={meta['axis']}"
        line3 = f"base={meta['base_iht']:.3f} run={meta['run_iht']:.3f}"
        draw.text((cell_x + 4, lbl_y),      line1, fill="black", font=font_lbl)
        draw.text((cell_x + 4, lbl_y + 16), line2, fill="black", font=font_lbl)
        draw.text((cell_x + 4, lbl_y + 32), line3, fill="black", font=font_lbl)

    return sheet


def main():
    case_index = load_case_index()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    comparisons: list[tuple[Image.Image, dict]] = []
    for case_id, run, label in CANDIDATES:
        if case_id not in case_index:
            raise KeyError(f"{case_id} not found in stressdoor.jsonl")
        ci = case_index[case_id]
        img, meta = build_comparison(case_id, run, label, ci)
        sub_dir = OUT_DIR / run
        sub_dir.mkdir(parents=True, exist_ok=True)
        out_path = sub_dir / f"{case_id}.png"
        img.save(out_path, "PNG")
        comparisons.append((img, meta))
        print(f"  wrote {out_path.relative_to(REPO)} "
              f"(base={meta['base_iht']:.3f} run={meta['run_iht']:.3f} "
              f"delta={meta['delta']:+.3f})")

    sheet = build_contact_sheet(comparisons)
    index_path = OUT_DIR / "index.png"
    sheet.save(index_path, "PNG")
    print(f"\nwrote {index_path.relative_to(REPO)} ({sheet.size[0]}x{sheet.size[1]})")
    print(f"total candidates: {len(comparisons)}")


if __name__ == "__main__":
    main()
