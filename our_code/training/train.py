"""CLI entry point for viewpoint-LoRA training on DINOv2 ViT-G/14.

Usage:
    python -m our_code.training.train --steps 1000 --batch_size 8 \
        --lr 1e-4 --output_dir checkpoints/lora_viewpoint/

Resume:
    python -m our_code.training.train --resume checkpoints/lora_viewpoint/step_500
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import TextIO

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel

from our_code.training.data import ViewpointPairDataset
from our_code.training.lora_dino import (
    apply_lora,
    cosine_loss,
    forward_features,
    load_frozen_dino,
    snapshot_base_state,
    verify_base_unchanged,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Viewpoint-LoRA training on DINOv2 ViT-G/14.")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--output_dir", type=str, default="checkpoints/lora_viewpoint/")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a step_N/ adapter dir. Optimizer.pt must sit alongside it.")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log(msg: str, *, stdout: TextIO = sys.stdout, file: TextIO | None = None) -> None:
    stdout.write(msg + "\n")
    stdout.flush()
    if file is not None:
        file.write(msg + "\n")
        file.flush()


def parse_resume_step(resume_path: str) -> int:
    base = os.path.basename(resume_path.rstrip("/"))
    if not base.startswith("step_"):
        raise ValueError(f"--resume must point at a step_N/ dir; got {resume_path!r}")
    return int(base.split("_", 1)[1])


def save_checkpoint(
    peft_model: PeftModel,
    optimizer: torch.optim.Optimizer,
    output_dir: str,
    step: int,
    final: bool = False,
) -> str:
    name = "final" if final else f"step_{step}"
    ckpt_dir = os.path.join(output_dir, name)
    os.makedirs(ckpt_dir, exist_ok=True)
    peft_model.save_pretrained(ckpt_dir)
    torch.save({
        "optimizer": optimizer.state_dict(),
        "step": step,
    }, os.path.join(ckpt_dir, "optimizer.pt"))
    return ckpt_dir


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    log_path = os.path.join(args.output_dir, "train.log")
    log_file = open(log_path, "a", buffering=1)

    log(f"[config] {json.dumps(vars(args), indent=2)}", file=log_file)

    base_model = load_frozen_dino(device=args.device, dtype=torch.float32)
    log(f"[model] DINOv2 ViT-G/14 loaded; params={sum(p.numel() for p in base_model.parameters()):,}",
        file=log_file)

    if args.resume:
        log(f"[resume] loading adapter from {args.resume}", file=log_file)
        peft_model = PeftModel.from_pretrained(base_model, args.resume, is_trainable=True)
        start_step = parse_resume_step(args.resume)
    else:
        peft_model = apply_lora(
            base_model, rank=args.rank, alpha=args.alpha, dropout=args.dropout,
        )
        start_step = 0

    peft_model.to(args.device)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(f"[model] trainable params={n_trainable:,} ({n_trainable / 1.1e9 * 100:.4f}% of base)",
        file=log_file)

    base_snapshot = snapshot_base_state(peft_model)
    verify_base_unchanged(peft_model, base_snapshot)
    log(f"[verify] base snapshot taken; {len(base_snapshot)} non-LoRA params under invariant.",
        file=log_file)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    if args.resume:
        opt_path = os.path.join(args.resume, "optimizer.pt")
        if os.path.isfile(opt_path):
            blob = torch.load(opt_path, map_location=args.device, weights_only=False)
            optimizer.load_state_dict(blob["optimizer"])
            log(f"[resume] optimizer state loaded from {opt_path}", file=log_file)
        else:
            log(f"[resume] WARNING: {opt_path} missing; optimizer reset.", file=log_file)

    dataset = ViewpointPairDataset(seed=args.seed)
    log(f"[data] {dataset.num_objects} objects, {dataset.num_photos} photos, "
        f"{len(dataset)} unordered same-object pairs.", file=log_file)

    # Step-0 init probe: forward only, no optimizer step. With rank-8 LoRA's
    # zero-init B matrix, the adapter is exactly identity at init, so this
    # is the frozen-encoder CLS cosine loss on two same-object views.
    with torch.no_grad():
        init_clean, init_paired = dataset.sample_batch(k=args.batch_size)
        init_clean = init_clean.to(args.device, non_blocking=True)
        init_paired = init_paired.to(args.device, non_blocking=True)
        with peft_model.disable_adapter():
            init_anchor = forward_features(peft_model, init_clean)
        init_positive = forward_features(peft_model, init_paired)
        init_loss = cosine_loss(init_anchor, init_positive).item()
        init_cls_cos = F.cosine_similarity(init_anchor[:, 0], init_positive[:, 0], dim=-1).mean().item()
        init_patch_cos = F.cosine_similarity(init_anchor[:, 1:], init_positive[:, 1:], dim=-1).mean().item()
    log(f"[step 0 init] loss={init_loss:.4f} cls_cos={init_cls_cos:.4f} "
        f"patch_cos={init_patch_cos:.4f} (no opt step; rank-{args.rank} LoRA "
        f"init is ~identity, so this is the frozen-encoder baseline)",
        file=log_file)

    peft_model.train()
    losses_window: list[float] = []
    cls_cos_window: list[float] = []
    patch_cos_window: list[float] = []
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(start_step + 1, args.steps + 1):
        clean_cpu, paired_cpu = dataset.sample_batch(k=args.batch_size)
        clean = clean_cpu.to(args.device, non_blocking=True)
        paired = paired_cpu.to(args.device, non_blocking=True)

        with torch.no_grad(), peft_model.disable_adapter():
            anchor = forward_features(peft_model, clean)

        positive = forward_features(peft_model, paired)
        loss = cosine_loss(anchor, positive)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses_window.append(loss.item())
        with torch.no_grad():
            cls_cos_window.append(
                F.cosine_similarity(anchor[:, 0], positive[:, 0], dim=-1).mean().item()
            )
            patch_cos_window.append(
                F.cosine_similarity(anchor[:, 1:], positive[:, 1:], dim=-1).mean().item()
            )

        if step % args.log_every == 0:
            mean_loss = sum(losses_window) / len(losses_window)
            mean_cls = sum(cls_cos_window) / len(cls_cos_window)
            mean_patch = sum(patch_cos_window) / len(patch_cos_window)
            elapsed = time.time() - t0
            sps = (step - start_step) / max(elapsed, 1e-6)
            log(f"[step {step:>5}/{args.steps}] loss={mean_loss:.4f} "
                f"cls_cos={mean_cls:.4f} patch_cos={mean_patch:.4f} "
                f"({sps:.2f} steps/s, {elapsed:.0f}s elapsed)", file=log_file)
            losses_window.clear()
            cls_cos_window.clear()
            patch_cos_window.clear()

        if step % args.save_every == 0:
            ckpt = save_checkpoint(peft_model, optimizer, args.output_dir, step)
            log(f"[save] step {step} -> {ckpt}", file=log_file)

    final = save_checkpoint(peft_model, optimizer, args.output_dir, args.steps, final=True)
    verify_base_unchanged(peft_model, base_snapshot)
    if args.device == "cuda":
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        log(f"[gpu] peak allocated: {peak_mib:,.0f} MiB", file=log_file)
    log(f"[done] final adapter -> {final}; total wall {time.time() - t0:.0f}s", file=log_file)
    log_file.close()


if __name__ == "__main__":
    main()
