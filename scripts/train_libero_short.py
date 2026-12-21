#!/usr/bin/env python3
"""Reproducible short joint-WAM training run on demo-isolated LIBERO splits."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, Subset

from sparseroute_wam.data import CalvinNPZDataset, LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.utils import GPUMemoryGuard


class LocalityBlockShuffleSampler(Sampler[int]):
    """Shuffle contiguous blocks while preserving within-block file locality."""

    def __init__(self, size: int, block_size: int, seed: int) -> None:
        if size < 1 or block_size < 1:
            raise ValueError("sampler size and block size must be positive")
        self.size = int(size)
        self.block_size = int(block_size)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        block_count = math.ceil(self.size / self.block_size)
        order = torch.randperm(block_count, generator=generator).tolist()
        self.epoch += 1
        for block_index in order:
            start = block_index * self.block_size
            yield from range(start, min(start + self.block_size, self.size))

    def __len__(self) -> int:
        return self.size


def move_batch(raw: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in raw.items()
    }


def concatenate_batches(primary: dict, replay: dict) -> dict:
    """Concatenate recovery and replay samples with their schema unchanged."""
    if primary.keys() != replay.keys():
        raise ValueError("recovery and replay batch schemas differ")
    merged = {}
    for key in primary:
        left, right = primary[key], replay[key]
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            merged[key] = torch.cat((left, right), dim=0)
        elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            merged[key] = list(left) + list(right)
        else:
            raise TypeError(f"unsupported replay batch field {key}: {type(left)}")
    return merged


def losses(
    model: SparseRouteWAM,
    batch: dict,
    mode: str,
    router_supervision_weight: float,
    phase_class_weights: torch.Tensor | None,
    gripper_loss_weight: float,
    action_history_dropout: float = 0.0,
    action_history_noise_std: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    action_history = batch.get("action_history")
    if model.training and action_history is not None:
        if action_history_dropout > 0:
            keep = (
                torch.rand(
                    (action_history.shape[0], 1, 1),
                    device=action_history.device,
                    dtype=torch.float32,
                )
                >= action_history_dropout
            ).to(action_history.dtype)
            action_history = action_history * keep
        if action_history_noise_std > 0:
            action_history = (
                action_history
                + action_history_noise_std * torch.randn_like(action_history)
            ).clamp(-1.0, 1.0)
    context = model.encode_context(
        batch["context_rgb"],
        batch["robot_state"],
        batch.get("language_features"),
        batch.get("language_tokens"),
        batch.get("language_mask"),
        batch.get("context_wrist") if model.use_wrist else None,
        action_history,
    )
    zero = context.new_zeros(())
    gripper = (
        model.gripper_training_loss(context, batch["future_actions_raw"])
        if mode != "world_only"
        else zero
    )
    if mode == "action_only":
        action = model.action_training_loss(context, batch["future_actions"])
        total = action + gripper_loss_weight * gripper
        return total, {
            "frame": zero, "events": zero, "action": action,
            "route": zero, "phase": zero, "phase_accuracy": zero,
            "gripper": gripper,
        }
    output = model.predict_world(context, batch["future_actions"])
    frame = F.l1_loss(output["future_rgb"], batch["future_rgb"])
    events = F.binary_cross_entropy_with_logits(output["event_logits"], batch["events"])
    expert_count = output["route_logits"].shape[-1]
    route = output["route_balance"] - 1.0 / expert_count
    phase = zero
    phase_accuracy = zero
    if router_supervision_weight > 0:
        if expert_count != 8 or "phase_labels" not in batch:
            raise ValueError("phase supervision requires v2 labels and exactly 8 experts")
        world_phase = F.cross_entropy(
            output["route_logits"].reshape(-1, expert_count),
            batch["phase_labels"].reshape(-1),
            weight=phase_class_weights,
        )
        policy_logits = output.get("policy_route_logits")
        if policy_logits is not None:
            policy_phase = F.cross_entropy(
                policy_logits.reshape(-1, expert_count),
                batch["phase_labels"].reshape(-1),
                weight=phase_class_weights,
            )
            phase = 0.5 * (world_phase + policy_phase)
            accuracy_logits = policy_logits
        else:
            phase = world_phase
            accuracy_logits = output["route_logits"]
        phase_accuracy = (
            accuracy_logits.argmax(dim=-1) == batch["phase_labels"]
        ).float().mean()
    action = (
        model.action_training_loss(context, batch["future_actions"])
        if mode == "joint"
        else zero
    )
    total = frame + 0.1 * events + 0.01 * route + router_supervision_weight * phase
    if mode == "joint":
        total = total + action + gripper_loss_weight * gripper
    return total, {
        "frame": frame, "events": events, "action": action, "route": route,
        "phase": phase, "phase_accuracy": phase_accuracy, "gripper": gripper,
    }


@torch.no_grad()
def evaluate(
    model: SparseRouteWAM,
    batch: dict,
    seed: int,
    mode: str,
    router_supervision_weight: float,
    phase_class_weights: torch.Tensor | None,
    gripper_loss_weight: float,
) -> dict[str, float]:
    model.eval()
    devices = [batch["future_actions"].device.index or 0] if batch["future_actions"].is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        total, terms = losses(
            model, batch, mode, router_supervision_weight, phase_class_weights,
            gripper_loss_weight,
        )
    return {"total": float(total), **{name: float(value) for name, value in terms.items()}}


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-kind", choices=["libero", "calvin"], default="libero")
    parser.add_argument(
        "--replay-manifest",
        type=Path,
        default=None,
        help="Optional base-demo manifest mixed 1:1 with each recovery batch.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional SparseRoute-WAM checkpoint used to initialize fine-tuning.",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--calvin-block-size", type=int, default=256,
        help="Shuffle CALVIN windows in contiguous blocks to retain NPZ cache locality.",
    )
    parser.add_argument("--hidden", type=int, default=992)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--capacity-factor", type=float, default=3.0)
    parser.add_argument(
        "--dispatch-mode",
        choices=["dense_reference", "grouped_sparse"],
        default="dense_reference",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--memory-cap-gib", type=float, default=50.0)
    parser.add_argument("--router-supervision-weight", type=float, default=0.0)
    parser.add_argument(
        "--action-route-conditioning",
        action="store_true",
        help="Condition action flow on a supervised future phase-route forecast.",
    )
    parser.add_argument(
        "--action-history-conditioning",
        action="store_true",
        help="Condition policy/world context on the previous five executed actions.",
    )
    parser.add_argument(
        "--action-history-dropout",
        type=float,
        default=0.0,
        help="Training-only probability of replacing an entire expert action history with zeros.",
    )
    parser.add_argument(
        "--action-history-noise-std",
        type=float,
        default=0.0,
        help="Training-only Gaussian noise applied to normalized expert action history.",
    )
    parser.add_argument(
        "--gripper-classifier",
        action="store_true",
        help="Use a dedicated route-conditioned binary LIBERO gripper head.",
    )
    parser.add_argument(
        "--gripper-loss-weight",
        type=float,
        default=0.0,
        help="Weight of dedicated gripper BCE (requires --gripper-classifier).",
    )
    parser.add_argument(
        "--initial-window-repeats",
        type=int,
        default=0,
        help="Repeat each left-padded episode-start training window this many times.",
    )
    parser.add_argument("--language-mode", choices=["hash", "tokens"], default="hash")
    parser.add_argument("--use-wrist", action="store_true")
    parser.add_argument(
        "--phase-class-weighting",
        choices=["none", "inverse_sqrt"],
        default="none",
    )
    parser.add_argument(
        "--mode", choices=["joint", "action_only", "world_only"], default="joint"
    )
    parser.add_argument(
        "--action-finetune-scope",
        choices=["full", "flow", "flow_output", "language_rows"],
        default="full",
        help="For action_only fine-tuning, optionally restrict trainable parameters.",
    )
    parser.add_argument(
        "--language-train-token-ids",
        type=int,
        nargs="*",
        default=[],
        help="Embedding rows updated by the language_rows action fine-tune scope.",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch size must be positive")
    if args.calvin_block_size < 1:
        raise ValueError("CALVIN block size must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.steps:
        raise ValueError("warmup steps must be in [0, steps)")
    if not 0.0 < args.min_lr_ratio <= 1.0:
        raise ValueError("min lr ratio must be in (0, 1]")
    if args.router_supervision_weight < 0:
        raise ValueError("router supervision weight must be non-negative")
    if args.gripper_loss_weight < 0 or args.initial_window_repeats < 0:
        raise ValueError("gripper weight and initial repeats must be non-negative")
    if not 0.0 <= args.action_history_dropout < 1.0:
        raise ValueError("action history dropout must be in [0, 1)")
    if args.action_history_noise_std < 0:
        raise ValueError("action history noise std must be non-negative")
    if (
        args.action_history_dropout > 0 or args.action_history_noise_std > 0
    ) and not args.action_history_conditioning:
        raise ValueError("action history corruption requires action-history conditioning")
    if (args.gripper_loss_weight > 0) != bool(args.gripper_classifier):
        raise ValueError("gripper classifier and positive loss weight must be enabled together")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dataset_class = CalvinNPZDataset if args.dataset_kind == "calvin" else LiberoHDF5Dataset
    train_dataset_options = {"stride": 2}
    val_dataset_options = {"stride": 4}
    if args.dataset_kind == "libero":
        train_dataset_options["initial_window_repeats"] = args.initial_window_repeats
        val_dataset_options["initial_window_repeats"] = int(
            args.initial_window_repeats > 0
        )
    train_data = dataset_class.from_manifest(
        args.manifest, split="train", **train_dataset_options
    )
    replay_data = (
        dataset_class.from_manifest(
            args.replay_manifest, split="train", **train_dataset_options
        )
        if args.replay_manifest is not None
        else None
    )
    val_data = dataset_class.from_manifest(
        args.manifest, split="val", **val_dataset_options
    )
    val_indices = sorted(
        np.random.default_rng(args.seed + 17).choice(
            len(val_data), size=min(256, len(val_data)), replace=False
        ).tolist()
    )
    val_subset = Subset(val_data, val_indices)
    generator = torch.Generator().manual_seed(args.seed)
    train_sampler = (
        LocalityBlockShuffleSampler(len(train_data), args.calvin_block_size, args.seed)
        if args.dataset_kind == "calvin"
        else None
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=generator,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
        drop_last=True,
    )
    replay_loader = (
        DataLoader(
            replay_data,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + 911),
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            pin_memory=True,
            drop_last=True,
        )
        if replay_data is not None
        else None
    )
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = GPUMemoryGuard(
        cap_gib=args.memory_cap_gib,
        warning_gib=min(48.0, args.memory_cap_gib - 1.0),
    )
    guard.configure()
    language_vocab_size = (
        len(manifest["language_contract"]["vocabulary"])
        if args.language_mode == "tokens"
        else None
    )
    model = SparseRouteWAM(
        hidden=args.hidden,
        experts=args.experts,
        top_k=args.top_k,
        capacity_factor=args.capacity_factor,
        dispatch_mode=args.dispatch_mode,
        action_route_conditioning=args.action_route_conditioning,
        action_history_conditioning=args.action_history_conditioning,
        gripper_classifier=args.gripper_classifier,
        language_mode=args.language_mode,
        language_vocab_size=language_vocab_size,
        use_wrist=args.use_wrist,
        state_dim=15 if args.dataset_kind == "calvin" else 9,
    )
    if args.init_checkpoint is not None:
        initial = torch.load(args.init_checkpoint, map_location="cpu")
        state = initial.get("model") if isinstance(initial, dict) else None
        if not isinstance(state, dict):
            raise ValueError("initial checkpoint does not contain a model state")
        model.load_state_dict(state, strict=True)
    model = model.to(device)
    phase_class_weights = None
    if args.router_supervision_weight > 0 and args.phase_class_weighting == "inverse_sqrt":
        counts = manifest["phase_contract"]["train_row_counts"]
        names = manifest["phase_contract"]["names"]
        values = np.asarray([1.0 / np.sqrt(max(float(counts[name]), 1.0)) for name in names])
        values /= values.mean()
        phase_class_weights = torch.tensor(values, device=device, dtype=torch.float32)
    effective_trainable_parameters = None
    if args.mode == "action_only":
        for module in (
            model.action_encoder,
            model.dynamics,
            model.frame_decoder,
            model.event_head,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        if args.action_finetune_scope != "full":
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            if args.action_finetune_scope == "flow":
                for parameter in model.action_flow.parameters():
                    parameter.requires_grad_(True)
            elif args.action_finetune_scope == "flow_output":
                final_layer = model.action_flow.net[-1]
                for parameter in final_layer.parameters():
                    parameter.requires_grad_(True)
            else:
                if model.language_embedding is None:
                    raise ValueError("language_rows requires token language mode")
                token_ids = sorted(set(args.language_train_token_ids))
                if not token_ids:
                    raise ValueError("language_rows requires at least one token id")
                row_count = model.language_embedding.weight.shape[0]
                if token_ids[0] < 0 or token_ids[-1] >= row_count:
                    raise ValueError("language training token id is out of range")
                embedding = model.language_embedding.weight
                embedding.requires_grad_(True)
                gradient_mask = torch.zeros_like(embedding)
                gradient_mask[token_ids] = 1
                embedding.register_hook(lambda gradient: gradient * gradient_mask)
                effective_trainable_parameters = len(token_ids) * embedding.shape[1]
    elif args.mode == "world_only":
        for parameter in model.action_flow.parameters():
            parameter.requires_grad_(False)
        if model.gripper_head is not None:
            for parameter in model.gripper_head.parameters():
                parameter.requires_grad_(False)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=0.0 if args.action_finetune_scope == "language_rows" else 0.01,
    )
    val_batch = move_batch(next(iter(val_loader)), device)
    validation_before = evaluate(
        model,
        val_batch,
        args.seed + 1,
        args.mode,
        args.router_supervision_weight,
        phase_class_weights,
        args.gripper_loss_weight,
    )
    memory = [guard.check("initialized")]
    history: list[dict[str, float | int]] = []
    iterator = iter(train_loader)
    replay_iterator = iter(replay_loader) if replay_loader is not None else None
    started = time.time()
    for step in range(args.steps):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        if replay_loader is not None:
            try:
                replay_raw = next(replay_iterator)
            except StopIteration:
                replay_iterator = iter(replay_loader)
                replay_raw = next(replay_iterator)
            raw = concatenate_batches(raw, replay_raw)
        batch = move_batch(raw, device)
        model.train()
        if step < args.warmup_steps:
            lr_ratio = (step + 1) / max(args.warmup_steps, 1)
        else:
            decay_steps = args.steps - args.warmup_steps
            progress = (
                1.0
                if decay_steps <= 1
                else (step - args.warmup_steps) / (decay_steps - 1)
            )
            lr_ratio = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
        current_lr = args.learning_rate * lr_ratio
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            total, terms = losses(
                model,
                batch,
                args.mode,
                args.router_supervision_weight,
                phase_class_weights,
                args.gripper_loss_weight,
                args.action_history_dropout,
                args.action_history_noise_std,
            )
        if not torch.isfinite(total):
            raise RuntimeError(f"non-finite loss at step {step}")
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient at step {step}")
        optimizer.step()
        history.append(
            {
                "step": step,
                "total": float(total.detach()),
                "grad_norm": float(grad_norm),
                "learning_rate": current_lr,
                **{name: float(value.detach()) for name, value in terms.items()},
            }
        )
        if step in {0, args.steps - 1}:
            memory.append(guard.check(f"step_{step}"))

    wall = time.time() - started
    validation_after = evaluate(
        model,
        val_batch,
        args.seed + 1,
        args.mode,
        args.router_supervision_weight,
        phase_class_weights,
        args.gripper_loss_weight,
    )
    model.eval()
    sampled = None
    sampled_finite = True
    if args.mode != "world_only":
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            context = model.encode_context(
                val_batch["context_rgb"],
                val_batch["robot_state"],
                val_batch.get("language_features"),
                val_batch.get("language_tokens"),
                val_batch.get("language_mask"),
                val_batch.get("context_wrist") if model.use_wrist else None,
                val_batch.get("action_history"),
            )
            sampled = model.sample_actions(context, steps=4)
        sampled_finite = bool(torch.isfinite(sampled).all())
    memory.append(guard.check("completed"))
    checkpoint_path = args.output_dir / "model_final.pt"
    atomic_torch_save(
        {
            "schema": "sparseroute-wam.checkpoint.v1",
            "model": model.state_dict(),
            "model_config": {
                "hidden": args.hidden,
                "experts": args.experts,
                "top_k": args.top_k,
                "capacity_factor": args.capacity_factor,
                "dispatch_mode": args.dispatch_mode,
                "action_route_conditioning": args.action_route_conditioning,
                "action_history_conditioning": args.action_history_conditioning,
                "action_history_dropout": args.action_history_dropout,
                "action_history_noise_std": args.action_history_noise_std,
                "gripper_classifier": args.gripper_classifier,
                "context_frames": 5,
                "horizon": 8,
                "action_dim": 7,
                "state_dim": 15 if args.dataset_kind == "calvin" else 9,
                "language_mode": args.language_mode,
                "language_vocab_size": language_vocab_size,
                "use_wrist": args.use_wrist,
                "expert_layout": "fused_grouped_bmm",
            },
            "manifest_content_sha256": manifest["content_sha256"],
            "steps": args.steps,
            "seed": args.seed,
            "mode": args.mode,
            "router_supervision_weight": args.router_supervision_weight,
            "gripper_loss_weight": args.gripper_loss_weight,
            "initial_window_repeats": args.initial_window_repeats,
            "phase_class_weighting": args.phase_class_weighting,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "min_lr_ratio": args.min_lr_ratio,
        },
        checkpoint_path,
    )
    result = {
        "schema": "sparseroute-wam.short-train.v1",
        "passed": sampled_finite and len(history) == args.steps,
        "manifest": str(args.manifest.resolve()),
        "replay_manifest": (
            str(args.replay_manifest.resolve())
            if args.replay_manifest is not None
            else None
        ),
        "manifest_content_sha256": manifest["content_sha256"],
        "device": str(device),
        "mode": args.mode,
        "action_finetune_scope": args.action_finetune_scope,
        "language_train_token_ids": args.language_train_token_ids,
        "language_mode": args.language_mode,
        "dataset_kind": args.dataset_kind,
        "init_checkpoint": (
            str(args.init_checkpoint.resolve())
            if args.init_checkpoint is not None
            else None
        ),
        "use_wrist": args.use_wrist,
        "router_supervision_weight": args.router_supervision_weight,
        "action_route_conditioning": args.action_route_conditioning,
        "action_history_conditioning": args.action_history_conditioning,
        "action_history_dropout": args.action_history_dropout,
        "action_history_noise_std": args.action_history_noise_std,
        "gripper_classifier": args.gripper_classifier,
        "gripper_loss_weight": args.gripper_loss_weight,
        "initial_window_repeats": args.initial_window_repeats,
        "phase_class_weighting": args.phase_class_weighting,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "min_lr_ratio": args.min_lr_ratio,
        "phase_class_weights": (
            None if phase_class_weights is None else phase_class_weights.cpu().tolist()
        ),
        "train_windows": len(train_data),
        "replay_windows": len(replay_data) if replay_data is not None else 0,
        "val_windows": len(val_subset),
        "val_full_windows": len(val_data),
        "val_sampling": "uniform_without_replacement_seeded",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "sampling": (
            {
                "mode": "locality_block_shuffle",
                "block_size": args.calvin_block_size,
                "seed": args.seed,
            }
            if args.dataset_kind == "calvin"
            else {"mode": "global_shuffle", "seed": args.seed}
        ),
        "parameter_counts": model.parameter_counts(),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
        "effective_trainable_parameters": (
            effective_trainable_parameters
            if effective_trainable_parameters is not None
            else sum(parameter.numel() for parameter in trainable_parameters)
        ),
        "validation_before": validation_before,
        "validation_after": validation_after,
        "sampled_actions_finite": sampled_finite,
        "sampled_actions_min": None if sampled is None else float(sampled.min()),
        "sampled_actions_max": None if sampled is None else float(sampled.max()),
        "history": history,
        "memory": memory,
        "wall_seconds": wall,
        "samples_per_second": args.steps * args.batch_size / max(wall, 1e-9),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
    }
    result_path = args.output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
