"""StressDoor benchmark runner.

Reads a JSONL of :class:`StressDoorCase` entries and runs the baseline
AnyDoor model on each, computing the full metric suite per case and
writing a CSV plus per-case generated images.

Usage
-----
::

    python -m our_code.benchmark.runner \\
        --jsonl our_code/benchmark/stressdoor_seed.jsonl \\
        --run-name session2_pipeline_test \\
        --warm-cache

Outputs
-------
``outputs/<run_name>/results.csv``
``outputs/<run_name>/images/<case_id>.png``

Design notes
------------
Relative paths in the JSONL are resolved against the repository root,
so paths can be written naturally as e.g. ``data/stressdoor/...``.
Metric-weight downloads are gated behind ``--warm-cache`` so they do
not pollute the ``runtime_sec`` column. The AnyDoor model is loaded
exactly once (on first import of the inference wrapper) and reused
across cases.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from typing import Tuple

import cv2
import numpy as np

from our_code.benchmark import metrics as M
from our_code.benchmark.schema import StressDoorCase, load_jsonl

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CSV_COLUMNS = [
    "case_id",
    "difficulty_axis",
    "clip",
    "dino",
    "lpips",
    "harm",
    "iht",
    "gen_image_path",
    "runtime_sec",
]


def _resolve(base_dir: str, path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(base_dir, path))


def _read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"failed to read {path}")
    if m.ndim == 3:
        m = m[:, :, 0]
    return (m > 128).astype(np.uint8)


def _read_reference_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"failed to read {path}")
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[:, :, :3]
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _reference_crop_masked(ref_rgb: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Tight crop of the masked object with background pixels zeroed out."""
    ys, xs = np.where(ref_mask > 0)
    if ys.size == 0:
        return ref_rgb.copy()
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    crop = ref_rgb[y1:y2, x1:x2].copy()
    local_mask = ref_mask[y1:y2, x1:x2]
    crop[local_mask == 0] = 0
    return crop


def _gen_crop(gen_rgb: np.ndarray, target_box: Tuple[int, int, int, int]) -> np.ndarray:
    H, W = gen_rgb.shape[:2]
    x1, y1, x2, y2 = target_box
    x1 = max(0, min(W, int(x1)))
    x2 = max(0, min(W, int(x2)))
    y1 = max(0, min(H, int(y1)))
    y2 = max(0, min(H, int(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid target_box {target_box} for image {(H, W)}")
    return gen_rgb[y1:y2, x1:x2].copy()


def run_benchmark(
    jsonl_path: str,
    run_name: str,
    out_root: str = "outputs",
    warm_cache: bool = True,
) -> str:
    """Run the baseline + metrics over every case in ``jsonl_path``."""
    jsonl_path = os.path.abspath(jsonl_path)
    cases = load_jsonl(jsonl_path)

    out_dir = os.path.abspath(os.path.join(out_root, run_name))
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "results.csv")

    # Seed non-torch RNGs before any model load.
    random.seed(0)
    np.random.seed(0)

    if warm_cache:
        print("[runner] warming metric-model caches...", flush=True)
        t_warm = time.time()
        M.warm_cache()
        print(f"[runner] warm_cache done in {time.time() - t_warm:.1f}s", flush=True)

    # Heavy import: triggers AnyDoor model load exactly once.
    import torch

    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    from our_code.inference.baseline_single_pair import generate

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for case in cases:
            ref_path = _resolve(REPO_ROOT, case.reference_object_path)
            ref_mask_path = _resolve(REPO_ROOT, case.reference_mask_path)
            scene_path = _resolve(REPO_ROOT, case.scene_path)
            shape_mask_path = (
                _resolve(REPO_ROOT, case.shape_mask_path)
                if case.shape_mask_path
                else None
            )

            t0 = time.time()
            gen_rgb = generate(
                reference_object_path=ref_path,
                reference_mask_path=ref_mask_path,
                scene_path=scene_path,
                target_box=case.target_box,
                shape_mask_path=shape_mask_path,
            )
            runtime = time.time() - t0

            gen_out_path = os.path.join(img_dir, f"{case.case_id}.png")
            cv2.imwrite(gen_out_path, gen_rgb[:, :, ::-1])

            ref_rgb = _read_reference_rgb(ref_path)
            ref_mask = _read_mask(ref_mask_path)
            ref_crop = _reference_crop_masked(ref_rgb, ref_mask)
            gen_crop = _gen_crop(gen_rgb, case.target_box)

            c = M.clip_score(ref_crop, gen_crop)
            d = M.dino_score(ref_crop, gen_crop)
            lp = M.lpips_score(ref_crop, gen_crop)
            h = M.harmonization_score(gen_rgb, case.target_box)
            iht = M.iht_score(d, h)

            writer.writerow(
                {
                    "case_id": case.case_id,
                    "difficulty_axis": case.difficulty_axis.value,
                    "clip": f"{c:.4f}",
                    "dino": f"{d:.4f}",
                    "lpips": f"{lp:.4f}",
                    "harm": f"{h:.4f}",
                    "iht": f"{iht:.4f}",
                    "gen_image_path": os.path.relpath(gen_out_path, REPO_ROOT),
                    "runtime_sec": f"{runtime:.2f}",
                }
            )
            fh.flush()
            print(
                f"[runner] {case.case_id} clip={c:.3f} dino={d:.3f} "
                f"lpips={lp:.3f} harm={h:.3f} iht={iht:.3f} rt={runtime:.1f}s",
                flush=True,
            )

    print(f"[runner] wrote {csv_path}", flush=True)
    return csv_path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="StressDoor benchmark runner")
    p.add_argument("--jsonl", required=True, help="Path to StressDoorCase JSONL file")
    p.add_argument(
        "--run-name",
        required=True,
        help="Run identifier; determines output directory under --out-root",
    )
    p.add_argument(
        "--out-root",
        default="outputs",
        help="Output root directory (default: outputs)",
    )
    p.add_argument(
        "--warm-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm metric-model caches before the timed loop "
        "(default: True; use --no-warm-cache to skip)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(
        jsonl_path=args.jsonl,
        run_name=args.run_name,
        out_root=args.out_root,
        warm_cache=args.warm_cache,
    )
