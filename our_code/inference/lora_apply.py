"""LoRA adapter installer for AnyDoor's DINOv2 identity encoder.

Loads a peft adapter (trained by ``our_code.training``) onto the bare
DINOv2 ViT-G/14 instance that lives inside AnyDoor's
``FrozenDinoV2Encoder``. The wrap targets the bare encoder so the
encoder's ImageNet normalization and 1536->1024 projector continue to
operate downstream of the adapter unchanged.

Preconditions:
- ``run_inference`` must be loaded (so
  ``run_inference.model.cond_stage_model.model`` — the bare DINOv2 —
  exists). Caller is ``baseline_single_pair`` after its
  ``from run_inference import ...`` line.
"""

from __future__ import annotations

import os
from typing import Optional

from peft import PeftModel

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))

# Module-level adapter handle so uninstall() can find it. peft injects
# LoRA layers into the base model in-place; the PeftModel object is a
# convenience wrapper for save/load and unload semantics.
_PEFT_HANDLE: Optional[PeftModel] = None
_BARE_ENCODER_REF: Optional[object] = None


def _bare_dino():
    import run_inference  # type: ignore[import-not-found]
    return run_inference.model.cond_stage_model.model


def _resolve(adapter_path: str) -> str:
    """Resolve a possibly-relative adapter path against the repo root.

    The wrapper chdir's into AnyDoor/ at module load, so a CLI-supplied
    relative path like ``checkpoints/lora_viewpoint/final`` would
    otherwise resolve against the wrong directory.
    """
    if os.path.isabs(adapter_path):
        return adapter_path
    return os.path.join(REPO_ROOT, adapter_path)


def install_lora(adapter_path: str) -> int:
    """Inject a trained LoRA adapter into AnyDoor's DINOv2 encoder.

    Parameters
    ----------
    adapter_path: directory containing peft adapter files
        (``adapter_config.json`` + ``adapter_model.safetensors``).

    Returns
    -------
    int — number of Linear modules that received a LoRA wrap. Should
    equal the number of target_modules the adapter was trained with
    (4 for the default rank-8 viewpoint adapter: blocks 36-39 attn.qkv).
    """
    global _PEFT_HANDLE, _BARE_ENCODER_REF
    if _PEFT_HANDLE is not None:
        raise RuntimeError(
            "LoRA already installed; call uninstall_lora() first to swap adapters."
        )

    bare = _bare_dino()
    _BARE_ENCODER_REF = bare

    resolved = _resolve(adapter_path)
    if not os.path.isfile(os.path.join(resolved, "adapter_config.json")):
        raise FileNotFoundError(
            f"adapter_config.json not found at {resolved}; "
            f"is this a peft adapter directory?"
        )

    peft_model = PeftModel.from_pretrained(bare, resolved, is_trainable=False)
    peft_model.eval()

    # peft injects LoRA into the base model in-place. The PeftModel return
    # value wraps the same base; the encoder's existing reference to
    # ``cond_stage_model.model`` already sees the LoRA-modified Linears.
    _PEFT_HANDLE = peft_model

    # Each LoRA-wrapped Linear gets a `.lora_A.default` child; count those
    # for a one-per-target_module tally.
    n_wrapped = sum(1 for n, _ in bare.named_modules() if n.endswith(".lora_A.default"))
    return n_wrapped


def uninstall_lora() -> None:
    """Restore the original DINOv2 Linears (LoRA removed)."""
    global _PEFT_HANDLE, _BARE_ENCODER_REF
    if _PEFT_HANDLE is None:
        return
    _PEFT_HANDLE.unload()
    _PEFT_HANDLE = None
    _BARE_ENCODER_REF = None
