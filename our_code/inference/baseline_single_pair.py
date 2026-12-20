"""Baseline single-pair inference wrapper.

Exports :func:`generate`, a pure function that runs AnyDoor's
``inference_single_image`` on a single (reference, scene) pair and
returns the generated RGB image as a numpy ``uint8`` array. The
module is import-safe: importing it once triggers the heavy model
load, and subsequent ``generate`` calls reuse that loaded model.

Running this file directly reproduces Session 1's validation render
(``outputs/session1_baseline/gen_res.png``) to prove the wrapper and
checkpoints remain in working order.

AnyDoor/ is kept vendor-pristine: no source or yaml edits. The
wrapper applies four in-process adjustments so the vendored code
runs under our environment and checkpoint layout:

1. ``chdir`` + ``sys.path.insert`` to AnyDoor/ so relative paths
   (``./configs/*.yaml``, ``./dinov2``) resolve.
2. A ``sys.modules`` shim so ``datasets`` resolves to AnyDoor's local
   namespace package, not Hugging Face's ``datasets`` (which shadows
   it because AnyDoor's subpackages lack ``__init__.py``).
3. ``torch.load`` monkey-patched to ``weights_only=False`` so the
   Lightning ckpt (optimizer state, Python objects) loads under
   torch >= 2.6 where the default flipped to True.
4. ``OmegaConf.load`` monkey-patched to substitute absolute checkpoint
   paths for the placeholder strings in ``inference.yaml`` and
   ``anydoor.yaml``. The yamls on disk stay unchanged; substitution
   happens in memory at each load.
5. If ``ANYDOOR_PLUS_USE_WAVELET=1`` is set in the environment, the
   reference-encoding ``sobel`` is replaced with a multi-scale wavelet
   detail map (see :mod:`our_code.inference.wavelet_hf`). Two optional
   companion env vars: ``ANYDOOR_PLUS_WAVELET_BASIS`` (default
   ``haar``) and ``ANYDOOR_PLUS_WAVELET_LEVEL`` (default ``2``). When
   unset or ``0``, baseline behavior is byte-for-byte unchanged.
6. If ``ANYDOOR_PLUS_USE_FUSION=1``, the DINO identity encoder is
   wrapped with a parallel CLIP-L/14 path; outputs are fused element-
   wise with ``ANYDOOR_PLUS_FUSION_WEIGHT`` weighting DINO (default
   ``0.5``; CLIP weight = ``1 - this``). See
   :mod:`our_code.inference.fusion`.
7. If ``ANYDOOR_PLUS_USE_CFG_SCHEDULE=1``, the DDIM sampler's CFG
   scale is replaced with a linear schedule from
   ``ANYDOOR_PLUS_CFG_HIGH`` (default ``12.0``) at the first / noisy
   step to ``ANYDOOR_PLUS_CFG_LOW`` (default ``6.0``) at the last /
   clean step. See :mod:`our_code.inference.cfg_schedule`.
8. If ``ANYDOOR_PLUS_REFINE_PASSES=N`` with ``N > 1``, ``generate()``
   runs the inference loop ``N`` times, feeding each pass's output
   back as the next pass's ``tar_image`` (same reference, same target
   mask). Default ``1`` (single pass; baseline behavior).
9. If ``ANYDOOR_PLUS_LORA_PATH`` is set to an adapter directory, a
   peft LoRA is loaded onto the bare DINOv2 encoder inside
   ``FrozenDinoV2Encoder`` (last 4 transformer blocks' attn.qkv).
   The wrapper's normalization + projector run unchanged on top of
   the adapted features. See :mod:`our_code.inference.lora_apply`.
"""
from __future__ import annotations

import functools
import os
import random
import sys
import types
from typing import Optional, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
ANYDOOR_DIR = os.path.join(REPO_ROOT, "AnyDoor")
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "session1_baseline")
ANYDOOR_CKPT = os.path.join(
    REPO_ROOT, "checkpoints", "anydoor_general", "epoch=1-step=8687.ckpt"
)
DINOV2_WEIGHT = os.path.join(
    REPO_ROOT, "checkpoints", "dinov2", "dinov2_vitg14_pretrain.pth"
)

os.makedirs(OUT_DIR, exist_ok=True)
os.chdir(ANYDOOR_DIR)
sys.path.insert(0, ANYDOOR_DIR)

_datasets_shim = types.ModuleType("datasets")
_datasets_shim.__path__ = [os.path.join(ANYDOOR_DIR, "datasets")]
sys.modules["datasets"] = _datasets_shim

import torch

_orig_torch_load = torch.load


@functools.wraps(_orig_torch_load)
def _torch_load_weights_only_false(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_weights_only_false

from omegaconf import OmegaConf

_orig_omegaconf_load = OmegaConf.load


def _omegaconf_load_with_paths(*args, **kwargs):
    cfg = _orig_omegaconf_load(*args, **kwargs)
    if OmegaConf.select(cfg, "pretrained_model") is not None:
        cfg.pretrained_model = ANYDOOR_CKPT
    if OmegaConf.select(cfg, "model.params.cond_stage_config.weight") is not None:
        cfg.model.params.cond_stage_config.weight = DINOV2_WEIGHT
    return cfg


OmegaConf.load = _omegaconf_load_with_paths

import cv2
import numpy as np

# WAVELET HF SWAP — opt-in via ANYDOOR_PLUS_USE_WAVELET (=1 to enable).
# Must run AFTER the sys.path + sys.modules['datasets'] shim are in
# place (so install_wavelet_sobel can ``import datasets.data_utils``)
# and BEFORE ``from run_inference import ...`` so run_inference's
# ``from datasets.data_utils import *`` binds the patched callable
# when it loads.
_USE_WAVELET = os.environ.get("ANYDOOR_PLUS_USE_WAVELET", "0").lower() in ("1", "true", "yes", "on")
if _USE_WAVELET:
    _WAVELET_BASIS = os.environ.get("ANYDOOR_PLUS_WAVELET_BASIS", "haar")
    _WAVELET_LEVEL = int(os.environ.get("ANYDOOR_PLUS_WAVELET_LEVEL", "2"))
    from our_code.inference.wavelet_hf import install_wavelet_sobel

    _n_patched = install_wavelet_sobel(wavelet=_WAVELET_BASIS, level=_WAVELET_LEVEL)
    print(
        f"[wrapper] wavelet HF map active: basis={_WAVELET_BASIS} "
        f"level={_WAVELET_LEVEL} bindings={_n_patched}",
        flush=True,
    )

from run_inference import inference_single_image

# P4 — DINO + CLIP identity fusion. Install AFTER run_inference loads
# (the FrozenDinoV2Encoder instance must exist on run_inference.model).
_USE_FUSION = os.environ.get("ANYDOOR_PLUS_USE_FUSION", "0").lower() in ("1", "true", "yes", "on")
if _USE_FUSION:
    _FUSION_WEIGHT = float(os.environ.get("ANYDOOR_PLUS_FUSION_WEIGHT", "0.5"))
    from our_code.inference.fusion import install_dino_clip_fusion

    install_dino_clip_fusion(weight_dino=_FUSION_WEIGHT)
    print(
        f"[wrapper] DINO+CLIP fusion active: weight_dino={_FUSION_WEIGHT}",
        flush=True,
    )

# P5 — Linear CFG scheduling. Install AFTER run_inference loads
# (the DDIMSampler instance must exist on run_inference.ddim_sampler).
_USE_CFG_SCHEDULE = os.environ.get("ANYDOOR_PLUS_USE_CFG_SCHEDULE", "0").lower() in ("1", "true", "yes", "on")
if _USE_CFG_SCHEDULE:
    _CFG_HIGH = float(os.environ.get("ANYDOOR_PLUS_CFG_HIGH", "12.0"))
    _CFG_LOW = float(os.environ.get("ANYDOOR_PLUS_CFG_LOW", "6.0"))
    from our_code.inference.cfg_schedule import install_cfg_schedule

    install_cfg_schedule(cfg_high=_CFG_HIGH, cfg_low=_CFG_LOW)
    print(
        f"[wrapper] CFG schedule active: linear {_CFG_HIGH} -> {_CFG_LOW}",
        flush=True,
    )

# P2 — LoRA adapter on DINOv2 identity encoder. Install AFTER run_inference
# loads (the bare DINOv2 must exist on
# run_inference.model.cond_stage_model.model).
_LORA_PATH = os.environ.get("ANYDOOR_PLUS_LORA_PATH", "")
if _LORA_PATH:
    from our_code.inference.lora_apply import install_lora

    _n_wrapped = install_lora(_LORA_PATH)
    print(
        f"[wrapper] LoRA active: path={_LORA_PATH} wrapped_modules={_n_wrapped}",
        flush=True,
    )

# P6 — Iterative refinement. Read at generate() call time, no install.
_REFINE_PASSES = int(os.environ.get("ANYDOOR_PLUS_REFINE_PASSES", "1"))
if _REFINE_PASSES > 1:
    print(f"[wrapper] iterative refinement active: {_REFINE_PASSES} passes", flush=True)


def _read_reference(
    reference_object_path: str, reference_mask_path: Optional[str]
) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(reference_object_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"failed to read {reference_object_path}")
    if reference_mask_path is not None:
        mask_raw = cv2.imread(reference_mask_path, cv2.IMREAD_UNCHANGED)
        if mask_raw is None:
            raise FileNotFoundError(f"failed to read {reference_mask_path}")
        if mask_raw.ndim == 3:
            mask_raw = mask_raw[:, :, 0]
        mask = (mask_raw > 128).astype(np.uint8)
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[:, :, :3]
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        if not (img.ndim == 3 and img.shape[-1] == 4):
            raise ValueError(
                f"reference_mask_path omitted but {reference_object_path} "
                f"is not RGBA (shape={img.shape})"
            )
        mask = (img[:, :, -1] > 128).astype(np.uint8)
        rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
    return rgb, mask


def _target_mask_from_box(
    scene_hw: Tuple[int, int], target_box: Tuple[int, int, int, int]
) -> np.ndarray:
    h, w = scene_hw
    x1, y1, x2, y2 = target_box
    x1 = max(0, min(w, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h, int(y1)))
    y2 = max(0, min(h, int(y2)))
    m = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = 1
    return m


def generate(
    reference_object_path: str,
    reference_mask_path: Optional[str],
    scene_path: str,
    target_box: Tuple[int, int, int, int],
    shape_mask_path: Optional[str] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Run baseline AnyDoor on a single (reference, scene) pair.

    Parameters
    ----------
    reference_object_path: path to reference RGB(A) image.
    reference_mask_path: path to binary mask of the object. If None,
        the alpha channel of the reference image is used and the
        reference must be RGBA.
    scene_path: path to background RGB image.
    target_box: ``(x1, y1, x2, y2)`` in scene coordinates. Used to
        build a rectangular target mask when ``shape_mask_path`` is
        None.
    shape_mask_path: optional path to a scene-sized binary mask that
        overrides the rectangular target mask (for non-rectangular
        placement shapes).
    seed: optional integer seed for torch, numpy, and random. When
        None (default) no seeding is applied and existing behavior is
        preserved exactly.

    Returns
    -------
    Generated image as a numpy ``uint8`` RGB array, shape ``(H, W, 3)``.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    ref_rgb, ref_mask = _read_reference(reference_object_path, reference_mask_path)

    scene_bgr = cv2.imread(scene_path)
    if scene_bgr is None:
        raise FileNotFoundError(f"failed to read {scene_path}")
    scene_rgb = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2RGB)

    if shape_mask_path is not None:
        m_raw = cv2.imread(shape_mask_path, cv2.IMREAD_UNCHANGED)
        if m_raw is None:
            raise FileNotFoundError(f"failed to read {shape_mask_path}")
        if m_raw.ndim == 3:
            m_raw = m_raw[:, :, 0]
        tar_mask = (m_raw > 128).astype(np.uint8)
        if tar_mask.shape[:2] != scene_rgb.shape[:2]:
            raise ValueError(
                f"shape_mask {shape_mask_path} shape {tar_mask.shape} "
                f"does not match scene {scene_rgb.shape[:2]}"
            )
    else:
        tar_mask = _target_mask_from_box(scene_rgb.shape[:2], target_box)

    if _REFINE_PASSES > 1:
        from our_code.inference.refinement import iterative_generate

        gen = iterative_generate(
            inference_single_image,
            ref_rgb,
            ref_mask,
            scene_rgb.copy(),
            tar_mask,
            n_passes=_REFINE_PASSES,
        )
    else:
        gen = inference_single_image(ref_rgb, ref_mask, scene_rgb.copy(), tar_mask)
    return gen.astype(np.uint8)


if __name__ == "__main__":
    REF_PATH = "./examples/TestDreamBooth/FG/01.png"
    BG_PATH = "./examples/TestDreamBooth/BG/000000309203_GT.png"
    BG_MASK_PATH = "./examples/TestDreamBooth/BG/000000309203_mask.png"

    bg_bgr = cv2.imread(BG_PATH)
    if bg_bgr is None:
        raise FileNotFoundError(BG_PATH)
    bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

    m_raw = cv2.imread(BG_MASK_PATH, cv2.IMREAD_UNCHANGED)
    if m_raw.ndim == 3:
        m_raw = m_raw[:, :, 0]
    ys, xs = np.where(m_raw > 128)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    gen = generate(
        reference_object_path=REF_PATH,
        reference_mask_path=None,
        scene_path=BG_PATH,
        target_box=bbox,
        shape_mask_path=BG_MASK_PATH,
    )

    h = bg_rgb.shape[0]
    ref_bgra = cv2.imread(REF_PATH, cv2.IMREAD_UNCHANGED)
    ref_rgb = cv2.cvtColor(ref_bgra[:, :, :3], cv2.COLOR_BGR2RGB)
    ref_resized = cv2.resize(ref_rgb, (h, h))
    vis = cv2.hconcat([ref_resized, bg_rgb, gen])
    save_path = os.path.join(OUT_DIR, "gen_res.png")
    cv2.imwrite(save_path, vis[:, :, ::-1])
    print(f"[wrapper] saved: {save_path}", flush=True)
