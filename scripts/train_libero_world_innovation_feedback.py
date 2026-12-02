#!/usr/bin/env python3
"""Train world-only incremental feedback on a frozen action proposal.

The optional context residual is retained for reproducing the earlier staged
experiment.  Omitting it trains directly on the Phase-52 proposal, which is
the deployment-matched path used by the final causal ablation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from latent_feedback import (
    WorldInnovationHead,
    build_from_payload,
    feedback_feature,
    world_innovation_feature,
)
from sparseroute_wam.data import LiberoHDF5Dataset
from train_libero_latent_feedback import build_model, encode, move_batch, proposal


@torch.no_grad()
def context_corrected(model, context_head, context, flow_steps: int):
    base = proposal(model, context, flow_steps)
    if context_head is None:
        return base, base
    zero = feedback_feature(model, context, base, "zero")
    return base, context_head(context, zero, base)


@torch.no_grad()
def evaluate(model, context_head, world_head, loader, device, flow_steps, mode, seed):
    model.eval(); world_head.eval()
    if context_head is not None:
        context_head.eval()
    totals = {name: 0.0 for name in ("base", "context", "world")}
    improved = 0; count = 0; elements = 0
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(seed)
    try:
        for raw in loader:
            batch = move_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                context = encode(model, batch)
                base, corrected = context_corrected(model, context_head, context, flow_steps)
                feature = world_innovation_feature(model, context, corrected, mode)
                final = world_head(feature, corrected)
            target = batch["future_actions"].float()
            errors = {
                "base": (base.float() - target).square(),
                "context": (corrected.float() - target).square(),
                "world": (final.float() - target).square(),
            }
            for name, error in errors.items(): totals[name] += float(error.sum())
            improved += int(
                (errors["world"].flatten(1).mean(1) < errors["context"].flatten(1).mean(1)).sum()
            )
            count += target.shape[0]; elements += target.numel()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
    metrics = {f"{name}_mse": value / elements for name, value in totals.items()}
    metrics["world_vs_context_relative_mse_percent"] = 100.0 * (
        metrics["world_mse"] / metrics["context_mse"] - 1.0
    )
    metrics["world_improved_window_fraction"] = improved / count
    metrics["windows"] = count
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--context-adapter", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--feedback-mode", choices=("latent", "zero"), required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--bottleneck", type=int, default=128)
    p.add_argument("--max-delta", type=float, default=0.25)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--validation-windows", type=int, default=512)
    p.add_argument("--seed", type=int, default=20260829)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(payload, device)
    context_head = None
    if args.context_adapter is not None:
        context_payload = torch.load(
            args.context_adapter, map_location="cpu", weights_only=False
        )
        context_head = build_from_payload(context_payload, device)
        for parameter in context_head.parameters():
            parameter.requires_grad_(False)
    config = payload["model_config"]
    world_head = WorldInnovationHead(
        hidden=int(config["hidden"]), experts=int(config["experts"]),
        horizon=int(config["horizon"]), action_dim=int(config["action_dim"]),
        bottleneck=args.bottleneck, max_delta=args.max_delta,
    ).to(device)
    train_data = LiberoHDF5Dataset.from_manifest(args.manifest, split="train", stride=2)
    val_data = LiberoHDF5Dataset.from_manifest(args.manifest, split="val", stride=4)
    indices = sorted(np.random.default_rng(args.seed + 17).choice(
        len(val_data), size=min(args.validation_windows, len(val_data)), replace=False
    ).tolist())
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), num_workers=args.workers,
        persistent_workers=args.workers > 0, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        Subset(val_data, indices), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True,
    )
    optimizer = torch.optim.AdamW(world_head.parameters(), lr=args.learning_rate, weight_decay=0.01)
    iterator = iter(train_loader); history = []; started = time.time()
    for step in range(args.steps):
        try: raw = next(iterator)
        except StopIteration: iterator = iter(train_loader); raw = next(iterator)
        batch = move_batch(raw, device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            context = encode(model, batch)
            _, corrected = context_corrected(model, context_head, context, args.flow_steps)
            feature = world_innovation_feature(model, context, corrected, args.feedback_mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            final = world_head(feature.detach(), corrected.detach())
            loss = F.mse_loss(final.float(), batch["future_actions"].float())
        loss.backward(); grad = torch.nn.utils.clip_grad_norm_(world_head.parameters(), 5.0); optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": float(loss), "grad_norm": float(grad)}
            history.append(row); print(json.dumps(row), flush=True)
    metrics = evaluate(
        model, context_head, world_head, val_loader, device,
        args.flow_steps, args.feedback_mode, args.seed + 1,
    )
    adapter_config = {
        "hidden": int(config["hidden"]), "experts": int(config["experts"]),
        "horizon": int(config["horizon"]), "action_dim": int(config["action_dim"]),
        "bottleneck": args.bottleneck, "max_delta": args.max_delta,
        "feedback_mode": args.feedback_mode,
    }
    torch.save({
        "schema": "ei-wam.world-innovation-feedback.v2", "adapter": world_head.state_dict(),
        "adapter_config": adapter_config, "base_checkpoint": str(args.checkpoint.resolve()),
        "context_adapter": (
            None if args.context_adapter is None else str(args.context_adapter.resolve())
        ),
        "proposal_flow_steps": args.flow_steps,
        "seed": args.seed,
    }, args.output_dir / "adapter_final.pt")
    result = {
        "schema": "ei-wam.world-innovation-feedback-train.v2",
        "feedback_mode": args.feedback_mode, "seed": args.seed, "steps": args.steps,
        "context_adapter": (
            None if args.context_adapter is None else str(args.context_adapter.resolve())
        ),
        "proposal_flow_steps": args.flow_steps,
        "adapter_parameters": sum(p.numel() for p in world_head.parameters()),
        "metrics": metrics, "history": history, "wall_seconds": time.time() - started,
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
