"""Iterative refinement wrapper for AnyDoor inference.

Runs ``inference_single_image`` ``n_passes`` times in sequence. Each
pass after the first feeds the previous pass's full RGB output back
in as the new ``tar_image`` (with the same reference and target
mask). The model thus re-inpaints the masked region using its
prior generation as scene context.

Hypothesis: a second pass refines pose / lighting / boundary
coherence by giving the model a near-correct draft to clean up
rather than a blank target.

Public API
----------
``iterative_generate(inference_fn, ref_image, ref_mask, tar_image,
                     tar_mask, n_passes)`` -> ``np.ndarray``
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def iterative_generate(
    inference_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ],
    ref_image: np.ndarray,
    ref_mask: np.ndarray,
    tar_image: np.ndarray,
    tar_mask: np.ndarray,
    n_passes: int = 1,
) -> np.ndarray:
    """Run ``inference_fn`` ``n_passes`` times, feeding pass i's output
    as pass i+1's ``tar_image``. Returns the final pass's output."""
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")

    cur_tar = tar_image
    out: np.ndarray = tar_image
    for _i in range(n_passes):
        out = inference_fn(ref_image, ref_mask, cur_tar.copy(), tar_mask)
        cur_tar = out.astype(np.uint8)
    return out
