"""DINO + CLIP identity fusion for AnyDoor reference encoding.

Wraps ``FrozenDinoV2Encoder.forward`` with a parallel CLIP ViT-L/14
vision-tower path. Both models output ``(B, 257, 1024)`` patch+CLS
tokens at the spatial resolution AnyDoor expects (1 CLS + 16x16=256
patches at 1024 hidden dim), so fusion is a straight element-wise
weighted mean -- no random projection, no spatial misalignment.

Hypothesis: redundant identity signal (DINO + CLIP) helps when
either pathway misfires on cases at the edge of its training
distribution.

Public API
----------
``install_dino_clip_fusion(weight_dino: float = 0.5)`` -> ``None``
``uninstall_dino_clip_fusion()`` -> ``None``

Pre-conditions
--------------
- ``run_inference`` must be loaded (so ``run_inference.model.cond_stage_model``
  -- the ``FrozenDinoV2Encoder`` instance -- exists). Caller is
  expected to install AFTER ``from run_inference import
  inference_single_image``.
- The encoder receives images in ``[0, 1]`` of shape ``(B, 3, 224,
  224)``; CLIP path renormalizes from DINO's effective input range
  with OpenAI CLIP's mean/std.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn


_ORIGINAL_FORWARD: Optional[Callable] = None
_ORIGINAL_ENCODER: Any = None
_CLIP_VISUAL: Optional[nn.Module] = None
_CLIP_DEVICE: Optional[torch.device] = None
_TRANSFORMER_HOOK = None
_HOOK_OUTPUT: Dict[str, Optional[torch.Tensor]] = {"x": None}

# OpenAI CLIP ViT-L/14 normalization
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _ensure_clip_loaded() -> None:
    """Lazy-load OpenCLIP ViT-L/14 visual tower and register a hook on
    its transformer to capture pre-pool ``(B, 257, 1024)`` tokens."""
    global _CLIP_VISUAL, _CLIP_DEVICE, _TRANSFORMER_HOOK
    if _CLIP_VISUAL is not None:
        return

    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visual = model.visual.to(device)
    _CLIP_VISUAL = visual
    _CLIP_DEVICE = device

    def _hook(_mod, _inp, output):
        # output may be (B, 257, 1024) batch-first or (257, B, 1024)
        # depending on the open_clip transformer convention; we
        # normalize to batch-first below.
        _HOOK_OUTPUT["x"] = output

    _TRANSFORMER_HOOK = visual.transformer.register_forward_hook(_hook)


def _clip_patch_tokens(image_01: torch.Tensor) -> torch.Tensor:
    """Run the CLIP visual transformer; return ``(B, 257, 1024)``."""
    visual = _CLIP_VISUAL
    device = _CLIP_DEVICE
    assert visual is not None and device is not None

    mean = torch.tensor(_CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_CLIP_STD, device=device).view(1, 3, 1, 1)
    x = image_01.to(device)
    if x.shape[-1] != 224:
        x = nn.functional.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False
        )
    x = (x - mean) / std

    _HOOK_OUTPUT["x"] = None
    _ = visual(x)  # discard pooled output; hook captures pre-pool tokens
    tokens = _HOOK_OUTPUT["x"]
    if tokens is None:
        raise RuntimeError("CLIP transformer forward hook did not fire")

    # Some open_clip transformer implementations return seq-first
    # (L, B, D); normalize to batch-first.
    if tokens.shape[0] == 257 and tokens.shape[1] == x.shape[0]:
        tokens = tokens.permute(1, 0, 2).contiguous()
    elif tokens.shape[0] == x.shape[0] and tokens.shape[1] == 257:
        pass  # already batch-first
    else:
        raise RuntimeError(
            f"unexpected CLIP transformer output shape {tuple(tokens.shape)}"
        )

    # ln_post is normally only applied to CLS in open_clip's forward;
    # apply per-token here to match the normalization convention DINOv2
    # uses internally (``x_norm_*`` are LayerNorm-applied).
    tokens = visual.ln_post(tokens)
    return tokens


def install_dino_clip_fusion(weight_dino: float = 0.5) -> None:
    """Replace the DINO encoder's forward with a fused (DINO + CLIP)
    forward. ``weight_dino`` in ``[0, 1]`` weights the DINO branch;
    CLIP gets ``1 - weight_dino``."""
    global _ORIGINAL_FORWARD, _ORIGINAL_ENCODER
    if not (0.0 <= weight_dino <= 1.0):
        raise ValueError(f"weight_dino must be in [0, 1], got {weight_dino}")

    import run_inference  # type: ignore[import-not-found]

    encoder = run_inference.model.cond_stage_model
    if _ORIGINAL_FORWARD is None:
        _ORIGINAL_FORWARD = encoder.forward
        _ORIGINAL_ENCODER = encoder

    _ensure_clip_loaded()

    @functools.wraps(_ORIGINAL_FORWARD)
    def _fused_forward(image):
        dino_hint = _ORIGINAL_FORWARD(image)
        if isinstance(image, list):
            image = torch.cat(image, 0)
        with torch.no_grad():
            clip_hint = _clip_patch_tokens(image)
        if clip_hint.shape != dino_hint.shape:
            raise RuntimeError(
                f"DINO+CLIP shape mismatch: dino={tuple(dino_hint.shape)} "
                f"clip={tuple(clip_hint.shape)}"
            )
        return weight_dino * dino_hint + (1.0 - weight_dino) * clip_hint.to(
            dino_hint.dtype
        )

    encoder.forward = _fused_forward


def uninstall_dino_clip_fusion() -> None:
    """Restore the original encoder forward and remove the CLIP hook."""
    global _ORIGINAL_FORWARD, _ORIGINAL_ENCODER, _TRANSFORMER_HOOK
    if _ORIGINAL_FORWARD is None:
        return
    _ORIGINAL_ENCODER.forward = _ORIGINAL_FORWARD
    if _TRANSFORMER_HOOK is not None:
        _TRANSFORMER_HOOK.remove()
        _TRANSFORMER_HOOK = None
    _ORIGINAL_FORWARD = None
    _ORIGINAL_ENCODER = None
