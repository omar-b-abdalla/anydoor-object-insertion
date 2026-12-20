"""Linear CFG (classifier-free guidance) scheduling for AnyDoor inference.

Replaces AnyDoor's constant ``unconditional_guidance_scale`` (default
``5.0`` in ``run_inference.inference_single_image``) with a linear
per-step schedule from ``cfg_high`` at the first DDIM step (high
``t``, near pure noise) down to ``cfg_low`` at the last DDIM step
(low ``t``, near final image).

Hypothesis: high CFG early forces strong identity adherence while
the latent is still noisy; low CFG late lets the harmonization /
naturalness terms dominate as the result resolves.

Implementation
--------------
``DDIMSampler.sample`` already supports per-step schedules via its
``ucg_schedule`` kwarg (verified live; see
``ldm/models/diffusion/ddim.py:159-161`` where the scalar
``unconditional_guidance_scale`` is overridden by ``ucg_schedule[i]``
inside the timestep loop). We monkey-patch the bound method on the
``run_inference.ddim_sampler`` singleton to inject a linear schedule
unless the caller passes one explicitly.

Public API
----------
``install_cfg_schedule(cfg_high: float = 12.0, cfg_low: float = 6.0)`` -> ``None``
``uninstall_cfg_schedule()`` -> ``None``

Pre-condition: ``run_inference`` must be loaded so that
``run_inference.ddim_sampler`` exists. Caller is expected to install
AFTER ``from run_inference import inference_single_image``.
"""
from __future__ import annotations

import functools
from typing import Callable, Optional

import numpy as np


_ORIGINAL_SAMPLE: Optional[Callable] = None


def install_cfg_schedule(cfg_high: float = 12.0, cfg_low: float = 6.0) -> None:
    """Patch ``run_inference.ddim_sampler.sample`` to inject a linear
    ``ucg_schedule`` from ``cfg_high`` (first/noisy step) to ``cfg_low``
    (last/clean step)."""
    global _ORIGINAL_SAMPLE
    import run_inference  # type: ignore[import-not-found]

    sampler = run_inference.ddim_sampler
    if _ORIGINAL_SAMPLE is None:
        _ORIGINAL_SAMPLE = sampler.sample

    @functools.wraps(_ORIGINAL_SAMPLE)
    def _patched(S, *args, **kwargs):
        # AnyDoor's ddim_sampling iterates from high t to low t, so
        # ucg_schedule[0] corresponds to the first (noisiest) step.
        if "ucg_schedule" not in kwargs or kwargs["ucg_schedule"] is None:
            kwargs["ucg_schedule"] = np.linspace(
                cfg_high, cfg_low, int(S)
            ).tolist()
        return _ORIGINAL_SAMPLE(S, *args, **kwargs)

    sampler.sample = _patched


def uninstall_cfg_schedule() -> None:
    """Restore the original ``DDIMSampler.sample`` bound method."""
    global _ORIGINAL_SAMPLE
    if _ORIGINAL_SAMPLE is None:
        return
    import run_inference  # type: ignore[import-not-found]

    run_inference.ddim_sampler.sample = _ORIGINAL_SAMPLE
    _ORIGINAL_SAMPLE = None
