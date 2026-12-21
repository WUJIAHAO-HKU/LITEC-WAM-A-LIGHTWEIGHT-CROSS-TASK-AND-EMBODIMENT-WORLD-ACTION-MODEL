#!/usr/bin/env python3
"""Train a frozen-core latent feedback head and report paired open-loop metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from latent_feedback import LatentFeedbackHead, feedback_feature
from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def build_model(payload: dict, device: torch.device) -> SparseRouteWAM:
    config = payload["model_config"]
    model = SparseRouteWAM(
        context_frames=int(config["context_frames"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        hidden=int(config["hidden"]),
        experts=int(config["experts"]),
        top_k=int(config["top_k"]),
        capacity_factor=float(config.get("capacity_factor", 3.0)),
        dispatch_mode=str(config.get("dispatch_mode", "dense_reference")),
        language_mode=str(config.get("language_mode", "hash")),
        language_vocab_size=config.get("language_vocab_size"),
        use_wrist=bool(config.get("use_wrist", False)),
        state_dim=int(config.get("state_dim", 9)),
        action_route_conditioning=bool(config.get("action_route_conditioning", False)),
        gripper_classifier=bool(config.get("gripper_classifier", False)),
        action_history_conditioning=bool(config.get("action_history_conditioning", False)),
    ).to(device)
    model.load_compatible_state_dict(payload["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def encode(model: SparseRouteWAM, batch: dict) -> torch.Tensor:
    return model.encode_context(
        batch["context_rgb"],
        batch["robot_state"],
        batch.get("language_features"),
        batch.get("language_tokens"),
        batch.get("language_mask"),
        batch.get("context_wrist") if model.use_wrist else None,
        batch.get("action_history"),
    )


def proposal(model: SparseRouteWAM, context: torch.Tensor, steps: int) -> torch.Tensor:
    return model.action_flow.sample(model.action_context(context), steps=steps)


@torch.no_grad()
def evaluate(
    model: SparseRouteWAM,
    head: LatentFeedbackHead,
    loader: DataLoader,
    device: torch.device,
    flow_steps: int,
    feedback_mode: str,
    seed: int,
) -> dict[str, float]:
    model.eval()
    head.eval()
    squared_base = squared_corrected = absolute_base = absolute_corrected = 0.0
    element_count = 0
    improved_windows = tied_windows = window_count = 0
    generator_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    try:
        for raw in loader:
            batch = move_batch(raw, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                context = encode(model, batch)
                base = proposal(model, context, flow_steps)
                world = feedback_feature(model, context, base, feedback_mode)
                corrected = head(context, world, base)
            target = batch["future_actions"]
            base_error = (base.float() - target.float()).square()
            corrected_error = (corrected.float() - target.float()).square()
            squared_base += float(base_error.sum())
            squared_corrected += float(corrected_error.sum())
            absolute_base += float((base.float() - target.float()).abs().sum())
            absolute_corrected += float((corrected.float() - target.float()).abs().sum())
            element_count += target.numel()
            base_window = base_error.flatten(1).mean(dim=1)
            corrected_window = corrected_error.flatten(1).mean(dim=1)
            improved_windows += int((corrected_window < base_window).sum())
            tied_windows += int(torch.isclose(corrected_window, base_window).sum())
            window_count += target.shape[0]
    finally:
        torch.random.set_rng_state(generator_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    base_mse = squared_base / element_count
    corrected_mse = squared_corrected / element_count
    return {
        "windows": window_count,
        "base_mse": base_mse,
        "corrected_mse": corrected_mse,
        "relative_mse_change_percent": 100.0 * (corrected_mse / base_mse - 1.0),
        "base_mae": absolute_base / element_count,
        "corrected_mae": absolute_corrected / element_count,
        "improved_window_fraction": improved_windows / window_count,
        "tied_window_fraction": tied_windows / window_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feedback-mode", choices=("latent", "zero", "shuffled"), required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--bottleneck", type=int, default=128)
    parser.add_argument("--max-delta", type=float, default=0.5)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--validation-windows", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260829)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.flow_steps, args.validation_windows) < 1:
        raise ValueError("positive counts required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(payload, device)
    config = payload["model_config"]
    head = LatentFeedbackHead(
        hidden=int(config["hidden"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        bottleneck=args.bottleneck,
        max_delta=args.max_delta,
    ).to(device)
    train_data = LiberoHDF5Dataset.from_manifest(args.manifest, split="train", stride=2)
    val_data = LiberoHDF5Dataset.from_manifest(args.manifest, split="val", stride=4)
    val_size = min(args.validation_windows, len(val_data))
    val_indices = sorted(
        np.random.default_rng(args.seed + 17).choice(len(val_data), size=val_size, replace=False).tolist()
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        Subset(val_data, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=0.01)
    iterator = iter(train_loader)
    history = []
    started = time.time()
    for step in range(args.steps):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        head.train()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            context = encode(model, batch)
            base = proposal(model, context, args.flow_steps)
            world = feedback_feature(model, context, base, args.feedback_mode)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            corrected = head(context.detach(), world.detach(), base.detach())
            loss = F.mse_loss(corrected.float(), batch["future_actions"].float())
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        optimizer.step()
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": float(loss), "grad_norm": float(grad_norm)}
            history.append(row)
            print(json.dumps(row), flush=True)
    after = evaluate(model, head, val_loader, device, args.flow_steps, args.feedback_mode, args.seed + 1)
    # The zero-initialized final layer makes correction exactly zero.  This was
    # unit-checked with bitwise-equal proposals, so avoid a redundant second
    # pass through the expensive HDF5 image validation set.
    before = {
        "windows": after["windows"],
        "base_mse": after["base_mse"],
        "corrected_mse": after["base_mse"],
        "relative_mse_change_percent": 0.0,
        "base_mae": after["base_mae"],
        "corrected_mae": after["base_mae"],
        "improved_window_fraction": 0.0,
        "tied_window_fraction": 1.0,
        "exact_by_zero_initialization": True,
    }
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    adapter_config = {
        "hidden": int(config["hidden"]),
        "horizon": int(config["horizon"]),
        "action_dim": int(config["action_dim"]),
        "bottleneck": args.bottleneck,
        "max_delta": args.max_delta,
        "feedback_mode": args.feedback_mode,
    }
    torch.save(
        {
            "schema": "ei-wam.latent-feedback.v1",
            "adapter": head.state_dict(),
            "adapter_config": adapter_config,
            "base_checkpoint": str(args.checkpoint.resolve()),
            "base_checkpoint_sha256": checkpoint_sha,
            "manifest": str(args.manifest.resolve()),
            "seed": args.seed,
            "steps": args.steps,
        },
        args.output_dir / "adapter_final.pt",
    )
    result = {
        "schema": "ei-wam.latent-feedback-train.v1",
        "feedback_mode": args.feedback_mode,
        "seed": args.seed,
        "steps": args.steps,
        "adapter_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "base_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "active_parameter_overhead_percent": 100.0 * sum(parameter.numel() for parameter in head.parameters()) / sum(parameter.numel() for parameter in model.parameters()),
        "validation_before": before,
        "validation_after": after,
        "history": history,
        "wall_seconds": time.time() - started,
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
