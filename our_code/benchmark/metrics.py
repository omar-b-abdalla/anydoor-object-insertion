"""StressDoor benchmark metrics.

Five metric functions plus a cache-warm helper:

* ``clip_score``, ``dino_score``, ``lpips_score`` take two uint8
  HxWx3 RGB crops (the reference-object region with its background
  zeroed out, and the generated object region) and return a scalar.
* ``harmonization_score`` takes the full generated image and the
  placement box and compares LAB color histograms between the object
  region and a 5-pixel dilation ring around it.
* ``iht_score`` composes DINO identity with harmonization via the
  geometric mean.

All model loads are lazy and cached via module-level singletons, so a
benchmark run pays each load cost once. Weight files download from
Hugging Face / torch hubs on first use; call :func:`warm_cache` before
a benchmark run so timing does not include one-off downloads.
"""
from __future__ import annotations

import functools
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@functools.lru_cache(maxsize=1)
def _clip_model():
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    model.eval().to(_device())
    return model, preprocess


@functools.lru_cache(maxsize=1)
def _dino_model():
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(_device())
    return model, processor


@functools.lru_cache(maxsize=1)
def _lpips_model():
    import lpips

    model = lpips.LPIPS(net="alex").eval().to(_device())
    return model


def _as_pil(arr: np.ndarray) -> Image.Image:
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(
            f"expected uint8 HxWx3 RGB, got dtype={arr.dtype} shape={arr.shape}"
        )
    return Image.fromarray(arr)


def clip_score(ref_crop: np.ndarray, gen_crop: np.ndarray) -> float:
    """Cosine similarity of CLIP image embeddings (ViT-B/32, OpenAI weights).

    Both crops are uint8 HxWx3 RGB. The reference crop must have its
    background zeroed out via the reference mask, so the metric
    measures identity of the object only, not any background bleed
    from around the reference object.
    """
    model, preprocess = _clip_model()
    dev = _device()
    with torch.no_grad():
        t_ref = preprocess(_as_pil(ref_crop)).unsqueeze(0).to(dev)
        t_gen = preprocess(_as_pil(gen_crop)).unsqueeze(0).to(dev)
        f_ref = model.encode_image(t_ref)
        f_gen = model.encode_image(t_gen)
        f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        f_gen = f_gen / f_gen.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos = (f_ref * f_gen).sum(dim=-1).item()
    return float(cos)


def dino_score(ref_crop: np.ndarray, gen_crop: np.ndarray) -> float:
    """Cosine similarity of DINOv2 ViT-B/14 CLS embeddings.

    Uses a different architecture (ViT-B/14) from AnyDoor's identity
    extractor (ViT-G/14) so the metric is independent of the model
    being evaluated. Both crops are uint8 HxWx3 RGB. The reference
    crop must have its background zeroed out via the reference mask,
    so the metric measures identity of the object only, not any
    background bleed from around the reference object.
    """
    model, processor = _dino_model()
    dev = _device()
    with torch.no_grad():
        inputs = processor(
            images=[_as_pil(ref_crop), _as_pil(gen_crop)],
            return_tensors="pt",
        ).to(dev)
        out = model(**inputs)
        feats = out.last_hidden_state[:, 0, :]
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos = (feats[0] * feats[1]).sum().item()
    return float(cos)


def lpips_score(ref_crop: np.ndarray, gen_crop: np.ndarray) -> float:
    """LPIPS perceptual distance (AlexNet variant). Lower is better.

    Both crops are uint8 HxWx3 RGB. Each is resized to 256x256 before
    scoring so the score does not depend on the raw crop resolution.
    """
    model = _lpips_model()
    dev = _device()

    def prep(x: np.ndarray) -> torch.Tensor:
        x = cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(x).float().permute(2, 0, 1) / 127.5 - 1.0
        return t.unsqueeze(0).to(dev)

    with torch.no_grad():
        d = model(prep(ref_crop), prep(gen_crop)).item()
    return float(d)


def _lab_histogram(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    bins: Tuple[int, int, int] = (8, 8, 8),
) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    pixels = lab[mask > 0].astype(np.float32)
    nbins = int(np.prod(bins))
    if pixels.shape[0] == 0:
        return np.ones(nbins, dtype=np.float32) / float(nbins)
    hist, _ = np.histogramdd(pixels, bins=list(bins), range=[(0.0, 256.0)] * 3)
    h = hist.astype(np.float32).ravel()
    total = h.sum()
    if total > 0:
        h /= total
    return h


def harmonization_score(
    generated_image: np.ndarray,
    target_box: Tuple[int, int, int, int],
) -> float:
    """Lighting/color harmonization via LAB histogram chi-square distance.

    Compares a LAB color histogram (8x8x8 bins) of the object region
    (inside ``target_box``) against a 5-pixel dilation ring around the
    box (dilated box minus the original box) within the same generated
    image.

    Returns similarity in (0, 1]; higher means better lighting/color
    match. The raw chi-square distance is recoverable as
    ``1.0 / score - 1.0``.
    """
    if generated_image.ndim != 3 or generated_image.shape[-1] != 3:
        raise ValueError("generated_image must be HxWx3 RGB")
    H, W = generated_image.shape[:2]
    x1, y1, x2, y2 = target_box
    x1 = max(0, min(W, x1))
    x2 = max(0, min(W, x2))
    y1 = max(0, min(H, y1))
    y2 = max(0, min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inside = np.zeros((H, W), dtype=np.uint8)
    inside[y1:y2, x1:x2] = 1
    kernel = np.ones((11, 11), dtype=np.uint8)  # 5-px dilation radius
    dilated = cv2.dilate(inside, kernel, iterations=1)
    ring = (dilated.astype(np.int16) - inside.astype(np.int16))
    ring = np.clip(ring, 0, 1).astype(np.uint8)
    if ring.sum() == 0:
        return 0.0
    h_obj = _lab_histogram(generated_image, inside)
    h_ring = _lab_histogram(generated_image, ring)
    denom = h_obj + h_ring
    safe_denom = np.where(denom > 0, denom, 1.0)
    chi2 = float(np.sum(np.where(denom > 0, (h_obj - h_ring) ** 2 / safe_denom, 0.0)))
    return 1.0 / (1.0 + chi2)


def iht_score(dino: float, harmonization: float) -> float:
    """Identity-Harmonization Tradeoff: geometric mean of DINO and harm.

    Expects both inputs in [0, 1]; negative values are floored at 0
    (DINO cosine can be negative for dissimilar objects). Returns
    ``sqrt(dino * harmonization)``.
    """
    d = max(0.0, float(dino))
    h = max(0.0, float(harmonization))
    return float((d * h) ** 0.5)


def warm_cache() -> None:
    """Instantiate all metric models so weight downloads happen up-front.

    Call this once before a benchmark run so the per-case ``runtime_sec``
    column does not include one-off weight downloads.
    """
    _clip_model()
    _dino_model()
    _lpips_model()


def compute_all(
    ref_crop: np.ndarray,
    gen_crop: np.ndarray,
    generated_image: np.ndarray,
    target_box: Tuple[int, int, int, int],
) -> dict:
    """Run all five metrics and return results as a dict.

    Convenience wrapper so the benchmark runner doesn't have to call
    each metric separately. Keys: clip, dino, lpips, harm, iht.

    Parameters
    ----------
    ref_crop: uint8 HxWx3 reference-object crop (background zeroed).
    gen_crop: uint8 HxWx3 generated-object crop (same region, same size).
    generated_image: uint8 HxWx3 full generated scene.
    target_box: (x1, y1, x2, y2) placement box in generated_image coords.
    """
    clip = clip_score(ref_crop, gen_crop)
    dino = dino_score(ref_crop, gen_crop)
    lpips = lpips_score(ref_crop, gen_crop)
    harm = harmonization_score(generated_image, target_box)
    iht = iht_score(dino, harm)
    return {"clip": clip, "dino": dino, "lpips": lpips, "harm": harm, "iht": iht}


__all__ = [
    "clip_score",
    "dino_score",
    "lpips_score",
    "harmonization_score",
    "iht_score",
    "warm_cache",
    "compute_all",
]
