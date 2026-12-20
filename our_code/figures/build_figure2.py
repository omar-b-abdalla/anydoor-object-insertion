"""Build Figure 2 — mask-collapse illustration on case occlusion_010.

Reproduces AnyDoor's full process_pairs reference-mask transformation
(bbox crop -> expand_image_mask ratio=1.2 -> pad_to_square -> resize to
224x224, then sobel's internal resize to 256x256 + 5x5 x2-iter binary
erosion) to demonstrate the C2 bottleneck. Composites five panels in a
1x5 strip: pipeline-input mask -> AnyDoor-internal 256x256 mask ->
eroded (zero) mask -> baseline_v1 render -> wavelet_v1 render (byte-
identical to baseline).

Side product: computes the 22-case mask-collapse list by MD5 hash
comparison of baseline_v1 vs wavelet_v1 PNG outputs and writes
outputs/baseline_v1/mask_collapse_cases.json as a tracked artifact.

Run from project root:
    python our_code/figures/build_figure2.py
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
REF_IMG = REPO / "data/stressdoor/references/cat/04.jpg"
REF_MASK = REPO / "data/stressdoor/masks/cat/04_mask.png"
BASELINE_RENDER = REPO / "outputs/baseline_v1/images/occlusion_010.png"
WAVELET_RENDER = REPO / "outputs/wavelet_v1/images/occlusion_010.png"
OUT = REPO / "paper/figures/figure2_mask_collapse.png"
COLLAPSE_JSON = REPO / "outputs/baseline_v1/mask_collapse_cases.json"

# Ensure AnyDoor's data_utils helpers are importable
sys.path.insert(0, str(REPO / "AnyDoor"))
from datasets.data_utils import (  # noqa: E402
    expand_image_mask,
    get_bbox_from_mask,
    pad_to_square,
)


def anydoor_pipeline_mask(ref_image: np.ndarray, ref_mask: np.ndarray):
    """Reproduce process_pairs reference-mask preprocessing (run_inference.py
    lines 46-79). Returns the 224x224 uint8 mask that is divided by 255 and
    passed to sobel() (and the masked reference image for context).
    """
    ref_mask_3 = np.stack([ref_mask, ref_mask, ref_mask], -1)
    masked = ref_image * ref_mask_3 + np.ones_like(ref_image) * 255 * (1 - ref_mask_3)

    y1, y2, x1, x2 = get_bbox_from_mask(ref_mask)
    masked = masked[y1:y2, x1:x2, :]
    cropped = ref_mask[y1:y2, x1:x2]

    masked, cropped = expand_image_mask(masked, cropped, ratio=1.2)
    masked = pad_to_square(masked, pad_value=255, random=False)
    masked = cv2.resize(masked, (224, 224)).astype(np.uint8)
    cropped3 = pad_to_square(np.stack([cropped, cropped, cropped], -1) * 255,
                              pad_value=0, random=False)
    cropped3 = cv2.resize(cropped3, (224, 224)).astype(np.uint8)
    return masked, cropped3[:, :, 0]


def anydoor_sobel_internals(img224: np.ndarray, mask224_uint8: np.ndarray,
                             thresh: int = 50):
    """Reproduce data_utils.sobel exactly (lines 17-37). Input is the 224x224
    uint8 mask (0 or 255) divided by 255 inside this function to match the
    real call `sobel(masked_ref_image_compose, ref_mask_compose/255)`.
    """
    mask = mask224_uint8.astype(np.float32) / 255.0
    img = cv2.resize(img224, (256, 256))
    mask256 = (cv2.resize(mask, (256, 256)) > 0.5).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(mask256, kernel, iterations=2)
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    sx = cv2.convertScaleAbs(sobelx)
    sy = cv2.convertScaleAbs(sobely)
    scharr = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
    scharr = np.max(scharr, -1) * eroded
    scharr[scharr < thresh] = 0.0
    scharr3 = np.stack([scharr, scharr, scharr], -1)
    hf_map = (scharr3.astype(np.float32) / 255 * img.astype(np.float32)).astype(np.uint8)
    return mask256, eroded, hf_map


def md5_file(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def compute_mask_collapse_list() -> dict:
    base_dir = REPO / "outputs/baseline_v1/images"
    wave_dir = REPO / "outputs/wavelet_v1/images"
    case_ids = []
    per_axis: dict[str, int] = {}
    for png in sorted(base_dir.glob("*.png")):
        match = wave_dir / png.name
        if not match.exists():
            continue
        if md5_file(png) == md5_file(match):
            cid = png.stem
            case_ids.append(cid)
            axis = cid.rsplit("_", 1)[0]
            per_axis[axis] = per_axis.get(axis, 0) + 1
    return {
        "n_cases": len(case_ids),
        "case_ids": case_ids,
        "per_axis_distribution": per_axis,
        "verification_method": (
            "md5 hash comparison of rendered PNG outputs from baseline_v1 vs "
            "wavelet_v1, hashes match exactly for cases whose eroded reference "
            "mask becomes empty"
        ),
    }


def build_figure() -> dict:
    img_bgr = cv2.imread(str(REF_IMG))
    mask_raw = cv2.imread(str(REF_MASK), cv2.IMREAD_GRAYSCALE)
    if img_bgr is None or mask_raw is None:
        raise FileNotFoundError(f"missing inputs: {REF_IMG} / {REF_MASK}")

    ref_image_rgb = img_bgr[:, :, ::-1]
    ref_mask_bin = (mask_raw > 128).astype(np.uint8)

    masked224, mask224 = anydoor_pipeline_mask(ref_image_rgb, ref_mask_bin)
    mask256, eroded, hf_map = anydoor_sobel_internals(masked224, mask224)

    base_render = cv2.imread(str(BASELINE_RENDER))[:, :, ::-1]
    wave_render = cv2.imread(str(WAVELET_RENDER))[:, :, ::-1]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    axes[0].imshow(mask256 * 255, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"(a) AnyDoor-internal 256x256 mask\n(after bbox crop, square-pad,\n"
        f"resize 224 then 256). nonzero = {int(mask256.sum())}",
        fontsize=8,
    )
    axes[1].imshow(eroded * 255, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"(b) after 5x5 x2-iter erosion\n(AnyDoor's data_utils.sobel)\n"
        f"nonzero = {int(eroded.sum())}",
        fontsize=8,
    )
    axes[2].imshow(hf_map[:, :, ::-1])
    axes[2].set_title(
        f"(c) Sobel HF-map\nmax = {int(hf_map.max())}", fontsize=8,
    )
    axes[3].imshow(base_render)
    axes[3].set_title("(d) baseline_v1 render", fontsize=8)
    axes[4].imshow(wave_render)
    axes[4].set_title("(e) wavelet_v1 render", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        "Figure 2 placeholder caption: occlusion_010 mask-collapse on "
        "AnyDoor's reference pipeline.",
        fontsize=9,
        y=0.04,
        wrap=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "mask256_nonzero": int(mask256.sum()),
        "eroded_nonzero": int(eroded.sum()),
        "hf_max": int(hf_map.max()),
    }


def main():
    info = build_figure()
    print(f"wrote {OUT}")
    print(f"  pipeline mask256 nonzero pixels = {info['mask256_nonzero']}")
    print(f"  eroded mask nonzero pixels      = {info['eroded_nonzero']}")
    print(f"  HF-map max value                = {info['hf_max']}")

    collapse = compute_mask_collapse_list()
    COLLAPSE_JSON.parent.mkdir(parents=True, exist_ok=True)
    COLLAPSE_JSON.write_text(json.dumps(collapse, indent=2))
    print(f"wrote {COLLAPSE_JSON}")
    print(f"  n_cases = {collapse['n_cases']}")
    print(f"  per_axis_distribution = {collapse['per_axis_distribution']}")


if __name__ == "__main__":
    main()
