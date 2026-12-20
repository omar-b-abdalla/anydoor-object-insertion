"""Wavelet-based high-frequency map for AnyDoor reference encoding.

Drop-in replacement for ``AnyDoor.datasets.data_utils.sobel`` that
swaps the single-scale Scharr edge step for a multi-scale wavelet
detail aggregation. All other steps of the original ``sobel()``
(input resize to 256, mask binarize + 5x5 erode x2, channel-max
collapse, ``thresh`` cutoff, replicate-to-3-channels, image
modulation, resize back to ``(W, H)``) are preserved unchanged so
the only distributional change reaching the model is the gradient
operator itself.

Wavelet basis defaults to ``'haar'`` (filter length 2; equivalent
to db1) -- the simplest orthonormal multi-scale basis, with no
smoothing prior of its own beyond the dyadic decomposition.
``level=2`` aggregates the level-1 (finest) and level-2
(one-octave-coarser) detail sub-bands, giving the model a
two-octave detail signal vs. Sobel's single octave.

Magnitudes are mean-aggregated across decomposition levels (not
summed) so the absolute scale stays comparable to single-scale
Scharr output, keeping the downstream ``thresh=50`` cutoff
semantically calibrated.

Public API
----------
``wavelet_edge_magnitude(img, wavelet, level)`` -> (H, W, 3) uint8
``wavelet_sobel(img, mask, thresh, wavelet, level)`` -> (H, W, 3) uint8
``install_wavelet_sobel(wavelet, level)`` -> int  (n bindings replaced)
``uninstall_wavelet_sobel()`` -> None

The installer iterates over ``sys.modules`` and replaces every
binding whose value ``is`` the original ``sobel`` callable. This
matters because all four AnyDoor call sites use
``from datasets.data_utils import *``, which pulls ``sobel`` into
their own module namespace at import time -- replacing only
``datasets.data_utils.sobel`` would leave those stale references
intact.
"""
from __future__ import annotations

import sys
from typing import Callable, List, Tuple

import cv2
import numpy as np
import pywt


_ORIGINAL_SOBEL: Callable | None = None
_PATCHED_MODULES: List[str] = []


def wavelet_edge_magnitude(
    img: np.ndarray,
    wavelet: str = "haar",
    level: int = 2,
) -> np.ndarray:
    """Multi-scale per-channel detail magnitude of an RGB image.

    Parameters
    ----------
    img:
        ``(H, W, 3)`` ``uint8`` RGB image.
    wavelet:
        pywt-compatible wavelet basis name. Default ``'haar'``.
    level:
        Number of decomposition levels to aggregate. Each level's
        ``|cH| + |cV| + |cD|`` detail magnitude is bilinearly
        upsampled to ``(H, W)`` and mean-aggregated across levels.

    Returns
    -------
    ``(H, W, 3)`` ``uint8`` array. Same shape and dtype as
    ``cv2.addWeighted(|sobel_x|, 0.5, |sobel_y|, 0.5, 0)`` in the
    original ``sobel()`` pipeline so downstream steps are byte-
    compatible.
    """
    if img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
        raise ValueError(
            "wavelet_edge_magnitude expects (H, W, 3) uint8, got "
            f"shape={img.shape} dtype={img.dtype}"
        )
    H, W, _ = img.shape
    out = np.zeros((H, W, 3), dtype=np.float64)
    for c in range(3):
        coeffs = pywt.wavedec2(img[:, :, c].astype(np.float64), wavelet, level=level)
        # coeffs = [cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)]
        details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = coeffs[1:]
        per_channel = np.zeros((H, W), dtype=np.float64)
        for cH, cV, cD in details:
            mag = np.abs(cH) + np.abs(cV) + np.abs(cD)
            if mag.shape != (H, W):
                mag = cv2.resize(mag, (W, H), interpolation=cv2.INTER_LINEAR)
            per_channel += mag
        out[:, :, c] = per_channel / float(len(details))
    return cv2.convertScaleAbs(out)  # clamps float -> uint8 in [0, 255]


def wavelet_sobel(
    img: np.ndarray,
    mask: np.ndarray,
    thresh: int = 50,
    wavelet: str = "haar",
    level: int = 2,
) -> np.ndarray:
    """Drop-in replacement for ``AnyDoor.datasets.data_utils.sobel``.

    Identical to the upstream function except the per-pixel gradient
    magnitude is sourced from a multi-scale wavelet decomposition
    instead of a single-scale Scharr filter.

    Parameters
    ----------
    img:
        ``(H, W, 3)`` ``uint8`` RGB reference image.
    mask:
        ``(H, W)`` float in ``[0, 1]`` (callers pass
        ``ref_mask_compose / 255``).
    thresh:
        Magnitude threshold below which detail pixels are zeroed.
        Default ``50`` (matches the original).
    wavelet, level:
        Forwarded to :func:`wavelet_edge_magnitude`.

    Returns
    -------
    ``(H, W, 3)`` ``uint8`` -- the input image modulated by the
    normalized detail magnitude, with the same spatial shape as
    the input and the same eroded-mask gating as the original.
    """
    H, W = img.shape[0], img.shape[1]
    img_256 = cv2.resize(img, (256, 256))
    mask_256 = (cv2.resize(mask, (256, 256)) > 0.5).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask_256 = cv2.erode(mask_256, kernel, iterations=2)

    # === ONLY change vs the original ===
    # Original: cv2.addWeighted(|cv2.Sobel x|, 0.5, |cv2.Sobel y|, 0.5, 0)
    scharr = wavelet_edge_magnitude(img_256, wavelet=wavelet, level=level)
    # ===================================

    scharr = np.max(scharr, -1) * mask_256
    scharr[scharr < thresh] = 0.0
    scharr = np.stack([scharr, scharr, scharr], -1)
    scharr = (
        scharr.astype(np.float32) / 255 * img_256.astype(np.float32)
    ).astype(np.uint8)
    scharr = cv2.resize(scharr, (W, H))
    return scharr


def install_wavelet_sobel(wavelet: str = "haar", level: int = 2) -> int:
    """Replace AnyDoor's ``sobel`` callable everywhere it is bound.

    Captures the original function reference on first call and
    rebinds every module-level attribute in ``sys.modules`` whose
    value ``is`` that original. Returns the number of bindings
    replaced (always >= 1: the canonical ``data_utils.sobel``).

    Designed for one-shot install per process. To switch to a
    different basis/level mid-process, call
    :func:`uninstall_wavelet_sobel` first; a second install without
    that restore will only refresh ``data_utils.sobel``, leaving any
    previously-patched downstream modules pointing at the older
    closure.

    Pre-condition
    -------------
    AnyDoor's ``sys.path`` setup must have already happened so that
    ``import datasets.data_utils`` resolves to AnyDoor's vendored
    module (the baseline wrapper does this).
    """
    global _ORIGINAL_SOBEL
    from datasets import data_utils as _data_utils  # type: ignore[import-not-found]

    if _ORIGINAL_SOBEL is None:
        _ORIGINAL_SOBEL = _data_utils.sobel

    def _patched(img: np.ndarray, mask: np.ndarray, thresh: int = 50) -> np.ndarray:
        return wavelet_sobel(img, mask, thresh=thresh, wavelet=wavelet, level=level)

    _data_utils.sobel = _patched
    _PATCHED_MODULES.clear()
    _PATCHED_MODULES.append(_data_utils.__name__)

    n_replaced = 1
    for mod in list(sys.modules.values()):
        if mod is None or mod is _data_utils:
            continue
        try:
            obj = getattr(mod, "sobel", None)
        except Exception:
            # Some modules (e.g. ``torch._classes``) raise on unknown attrs
            # via a custom ``__getattr__`` rather than returning the default.
            continue
        if obj is _ORIGINAL_SOBEL:
            setattr(mod, "sobel", _patched)
            _PATCHED_MODULES.append(mod.__name__)
            n_replaced += 1
    return n_replaced


def uninstall_wavelet_sobel() -> None:
    """Restore the original ``sobel`` binding on every patched module.

    No-op if :func:`install_wavelet_sobel` was never called.
    """
    if _ORIGINAL_SOBEL is None:
        return
    for mod_name in _PATCHED_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            setattr(mod, "sobel", _ORIGINAL_SOBEL)
    _PATCHED_MODULES.clear()
