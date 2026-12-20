"""LoRA setup and feature extraction for AnyDoor's DINOv2 ViT-G/14 encoder.

We wrap the fused qkv Linear in the last 4 transformer blocks
(blocks 36-39 of 40) with rank-8 LoRA. Trainable parameter count is
~195k vs the 1.1B base; base weights are never modified.

We bypass AnyDoor's FrozenDinoV2Encoder wrapper here — the wrapper's
job is in-flight ImageNet normalization plus a 1536->1024 projector
for ControlLDM's cross-attention. For LoRA training we want the
encoder's native 1536-dim feature space (the projector is downstream
and not part of identity learning), and we apply ImageNet norm in
the dataloader so the model just sees ready-to-go tensors.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DINOV2_MODULE_DIR = os.path.join(REPO_ROOT, "AnyDoor", "dinov2")
DINOV2_WEIGHT_PATH = os.path.join(REPO_ROOT, "checkpoints", "dinov2", "dinov2_vitg14_pretrain.pth")

LORA_TARGET_BLOCKS: tuple[int, ...] = (36, 37, 38, 39)


def _ensure_dinov2_on_path() -> None:
    if DINOV2_MODULE_DIR not in sys.path:
        sys.path.insert(0, DINOV2_MODULE_DIR)


def load_frozen_dino(device: str = "cuda", dtype: torch.dtype = torch.float32) -> nn.Module:
    """Build DINOv2 ViT-G/14, load AnyDoor's bundled weights, freeze."""
    _ensure_dinov2_on_path()
    from hubconf import dinov2_vitg14  # type: ignore[import-not-found]

    model = dinov2_vitg14(pretrained=False)
    state_dict = torch.load(DINOV2_WEIGHT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.to(device=device, dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def lora_target_module_names(blocks: Iterable[int] = LORA_TARGET_BLOCKS) -> list[str]:
    return [f"blocks.{i}.attn.qkv" for i in blocks]


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    blocks: Iterable[int] = LORA_TARGET_BLOCKS,
) -> PeftModel:
    """Wrap the chosen qkv Linears with LoRA adapters.

    Returns a PeftModel where only LoRA parameters require grad. The
    base DINOv2 weights remain frozen and untouched (peft adds new
    modules; it does not mutate existing weights).
    """
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=lora_target_module_names(blocks),
    )
    peft_model = get_peft_model(model, config)
    return peft_model


def forward_features(model: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Extract (B, 257, 1536) patch+CLS tokens, matching AnyDoor's hint shape.

    Image must already be ImageNet-normalized at 224x224 RGB in (B,3,H,W).
    Routes through DINOv2's native forward_features regardless of whether
    `model` is a bare encoder or peft-wrapped — peft __getattr__ falls
    through to the base module.
    """
    out = model.forward_features(image)
    cls = out["x_norm_clstoken"].unsqueeze(1)   # (B, 1, 1536)
    patch = out["x_norm_patchtokens"]            # (B, 256, 1536)
    return torch.cat([cls, patch], dim=1)        # (B, 257, 1536)


def cosine_loss(anchor: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """1 - mean cosine similarity over the CLS token only.

    For viewpoint-pair training, patch tokens at the same (i,j) index see
    different parts of the object across views, so token-level cosine on
    patch tokens minimizes against an unreachable target (CP3 diagnostic
    showed patch cos~0.28 for same-object different-view pairs, regardless
    of training). The CLS token aggregates the full crop and IS
    view-comparable (CP3 showed CLS cos~0.86 init for our pairs, with
    headroom toward 1.0).

    Patch tokens still flow through the LoRA-adapted blocks 36-39 and
    inherit any invariance the encoder learns while pushing CLS; they
    are simply not part of the loss objective directly.

    Both tensors shape (B, T, D); only token 0 (CLS) contributes.
    """
    if anchor.shape != positive.shape:
        raise ValueError(f"shape mismatch: {anchor.shape} vs {positive.shape}")
    cls_a = anchor[:, 0, :]    # (B, D)
    cls_p = positive[:, 0, :]  # (B, D)
    cos = F.cosine_similarity(cls_a, cls_p, dim=-1)  # (B,)
    return (1.0 - cos).mean()


def snapshot_base_state(peft_model: PeftModel) -> dict[str, torch.Tensor]:
    """Capture base (non-LoRA) parameters for later equality verification.

    LoRA-injected params have 'lora_' in their name; the base params are
    everything else. We clone to CPU so a few hundred steps of training
    don't silently mutate our ground-truth.
    """
    snap: dict[str, torch.Tensor] = {}
    for name, param in peft_model.named_parameters():
        if "lora_" in name:
            continue
        snap[name] = param.detach().cpu().clone()
    return snap


def verify_base_unchanged(peft_model: PeftModel, snapshot: dict[str, torch.Tensor]) -> None:
    """Raise if any non-LoRA parameter has drifted from the snapshot."""
    for name, param in peft_model.named_parameters():
        if "lora_" in name:
            continue
        ref = snapshot.get(name)
        if ref is None:
            raise RuntimeError(f"snapshot missing parameter {name}")
        cur = param.detach().cpu()
        if not torch.equal(cur, ref):
            max_delta = (cur - ref).abs().max().item()
            raise RuntimeError(
                f"base parameter {name} changed (max abs delta {max_delta:.3e})"
            )
