#!/usr/bin/env python3
"""Train the isolated ARX5 path while keeping the LIBERO champion immutable."""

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
from torch.utils.data import DataLoader, WeightedRandomSampler

from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import (
    EmbodimentIsolatedSparseRouteWAM,
    SparseRouteWAM,
)


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_backbone(checkpoint: dict) -> SparseRouteWAM:
    config = checkpoint["model_config"]
    model = SparseRouteWAM(
        context_frames=int(config["context_frames"]),
        horizon=int(config["horizon"]),
        state_dim=int(config["state_dim"]),
        action_dim=int(config["action_dim"]),
        language_mode=str(config.get("language_mode", "hash")),
        language_vocab_size=config.get("language_vocab_size"),
        use_wrist=bool(config.get("use_wrist", False)),
        hidden=int(config["hidden"]),
        experts=int(config["experts"]),
        top_k=int(config["top_k"]),
        capacity_factor=float(config.get("capacity_factor", 3.0)),
        dispatch_mode=str(config.get("dispatch_mode", "dense_reference")),
        action_route_conditioning=bool(
            config.get("action_route_conditioning", False)
        ),
        gripper_classifier=bool(config.get("gripper_classifier", False)),
        action_history_conditioning=bool(
            config.get("action_history_conditioning", False)
        ),
    )
    model.load_compatible_state_dict(checkpoint["model"], strict=True)
    return model


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backbone_fingerprint(model: SparseRouteWAM) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(
    model: EmbodimentIsolatedSparseRouteWAM,
    loader: DataLoader,
    device: torch.device,
    maximum_batches: int,
    flow_steps: int,
    anchor_weight: float,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    samples = 0
    absolute_errors = []
    for batch_index, raw in enumerate(loader):
        if batch_index >= maximum_batches:
            break
        batch = move_batch(raw, device)
        losses = model.arx5_losses(batch)
        batch_size = int(batch["future_actions"].shape[0])
        for name, value in losses.items():
            if value.ndim == 0:
                totals[name] = totals.get(name, 0.0) + float(value) * batch_size
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(20260831 + batch_index)
            predicted = model.sample_arx5_actions(
                batch, steps=flow_steps, anchor_weight=anchor_weight
            )
        absolute_errors.append((predicted - batch["future_actions"]).abs().cpu())
        samples += batch_size
    if not samples:
        raise RuntimeError("validation loader produced no samples")
    error = torch.cat(absolute_errors)
    metrics = {f"loss_{name}": value / samples for name, value in totals.items()}
    metrics.update(
        {
            "samples": samples,
            "normalized_action_mae": float(error.mean()),
            "normalized_joint_mae": float(error[..., :6].mean()),
            "normalized_first_joint_mae": float(error[:, 0, :6].mean()),
            "normalized_joint_p95": float(torch.quantile(error[..., :6], 0.95)),
            "normalized_gripper_mae": float(error[..., 6].mean()),
        }
    )
    return metrics


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-adapter-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--allow-task-vocabulary-expansion",
        action="store_true",
        help=(
            "Warm-start from a checkpoint whose task vocabulary is an exact "
            "prefix of the current manifest. Existing embeddings are copied "
            "exactly and new rows start from their mean."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--latent-action-dim", type=int, default=16)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--flow-loss-weight", type=float, default=1.0)
    parser.add_argument("--anchor-loss-weight", type=float, default=0.5)
    parser.add_argument("--first-step-loss-weight", type=float, default=0.0)
    parser.add_argument("--native-first-step-loss-weight", type=float, default=0.0)
    parser.add_argument("--first-gripper-loss-weight", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-val-windows", type=int, default=1024)
    parser.add_argument("--feature-cache-root", type=Path, default=None)
    parser.add_argument("--available-cache-only", action="store_true")
    parser.add_argument(
        "--state-mode",
        choices=("recorded", "online-derived", "calibrated-derived"),
        default="calibrated-derived",
        help="Match proprioception to the official online observation path.",
    )
    parser.add_argument(
        "--train-tasks",
        nargs="*",
        default=None,
        help="Optional subset of manifest tasks; task indices remain manifest-stable.",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("natural", "task-balanced", "task-robot-balanced"),
        default="task-robot-balanced",
        help="Balance macro task/robot coverage instead of sampling by trajectory length.",
    )
    parser.add_argument(
        "--task-sampling-multiplier",
        action="append",
        default=[],
        metavar="TASK=WEIGHT",
        help="Optional positive multiplier applied after macro balancing; repeat per task.",
    )
    parser.add_argument(
        "--robot-sampling-multiplier",
        action="append",
        default=[],
        metavar="ROBOT=WEIGHT",
        help=(
            "Optional positive multiplier for a robot domain after macro balancing; "
            "repeat per robot ID. Useful for worst-domain robust adaptation."
        ),
    )
    parser.add_argument(
        "--phase-sampling-multiplier",
        action="append",
        default=[],
        metavar="PHASE=WEIGHT",
        help="Optional positive multiplier for first-future-step phase 0..4.",
    )
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument(
        "--unfreeze-shared-temporal",
        action="store_true",
        help=(
            "Ablation only: allow ARX5 gradients to update the shared temporal "
            "encoder. The default embodiment-isolated path remains unchanged."
        ),
    )
    args = parser.parse_args()
    if min(
        args.steps,
        args.batch_size,
        args.eval_every,
        args.val_batches,
        args.cpu_threads,
    ) < 1:
        raise ValueError("training sizes must be positive")
    if not 0.0 <= args.anchor_weight <= 1.0:
        raise ValueError("anchor weight must be in [0, 1]")
    if (
        args.flow_loss_weight < 0.0
        or args.anchor_loss_weight <= 0.0
        or args.first_step_loss_weight < 0.0
        or args.native_first_step_loss_weight < 0.0
        or args.first_gripper_loss_weight < 0.0
    ):
        raise ValueError(
            "flow/first-step losses must be nonnegative and anchor loss positive"
        )

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_torch(args.base_checkpoint)
    backbone = build_backbone(checkpoint)
    initial_fingerprint = backbone_fingerprint(backbone)
    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    task_sampling_multipliers = {}
    for specification in args.task_sampling_multiplier:
        if "=" not in specification:
            raise ValueError(
                f"invalid task sampling multiplier {specification!r}; expected TASK=WEIGHT"
            )
        task, raw_weight = specification.rsplit("=", 1)
        if task not in manifest_payload["tasks"]:
            raise ValueError(f"unknown task sampling multiplier task: {task}")
        weight = float(raw_weight)
        if weight <= 0.0:
            raise ValueError("task sampling multipliers must be positive")
        task_sampling_multipliers[task] = weight
    available_robot_ids = {
        str(item["robot_id"]) for item in manifest_payload["episodes"]
    }
    robot_sampling_multipliers = {}
    for specification in args.robot_sampling_multiplier:
        if "=" not in specification:
            raise ValueError(
                f"invalid robot sampling multiplier {specification!r}; "
                "expected ROBOT=WEIGHT"
            )
        robot_id, raw_weight = specification.rsplit("=", 1)
        if robot_id not in available_robot_ids:
            raise ValueError(f"unknown robot sampling multiplier robot: {robot_id}")
        weight = float(raw_weight)
        if weight <= 0.0:
            raise ValueError("robot sampling multipliers must be positive")
        robot_sampling_multipliers[robot_id] = weight
    phase_sampling_multipliers = {}
    for specification in args.phase_sampling_multiplier:
        if "=" not in specification:
            raise ValueError(
                f"invalid phase sampling multiplier {specification!r}; expected PHASE=WEIGHT"
            )
        raw_phase, raw_weight = specification.rsplit("=", 1)
        phase = int(raw_phase)
        weight = float(raw_weight)
        if phase not in range(5) or weight <= 0.0:
            raise ValueError("phase multipliers require phase 0..4 and positive weight")
        phase_sampling_multipliers[phase] = weight
    model = EmbodimentIsolatedSparseRouteWAM(
        backbone,
        arx5_tasks=len(manifest_payload["tasks"]),
        adapter_rank=args.adapter_rank,
        latent_action_dim=args.latent_action_dim,
    ).to(device)
    model.arx5_flow_loss_weight = float(args.flow_loss_weight)
    model.arx5_anchor_loss_weight = float(args.anchor_loss_weight)
    model.arx5_first_step_loss_weight = float(args.first_step_loss_weight)
    model.arx5_native_first_step_loss_weight = float(
        args.native_first_step_loss_weight
    )
    model.arx5_first_gripper_loss_weight = float(args.first_gripper_loss_weight)
    base_checkpoint_sha256 = file_sha256(args.base_checkpoint)
    initial_history = []
    task_vocabulary_expansion = None
    if args.initial_adapter_checkpoint is not None:
        initial_adapter = load_torch(args.initial_adapter_checkpoint)
        if initial_adapter.get("base_checkpoint_sha256") != base_checkpoint_sha256:
            raise ValueError("initial adapter/base checkpoint SHA256 mismatch")
        target_ei_config = {
            "arx5_tasks": len(manifest_payload["tasks"]),
            "arx5_state_dim": 14,
            "latent_action_dim": args.latent_action_dim,
            "adapter_rank": args.adapter_rank,
            "phase_classes": 5,
        }
        initial_ei_config = initial_adapter.get("ei_config")
        adapter_state = initial_adapter["adapter"]
        if initial_ei_config != target_ei_config:
            comparable_initial = dict(initial_ei_config or {})
            comparable_target = dict(target_ei_config)
            initial_task_count = int(comparable_initial.pop("arx5_tasks", -1))
            target_task_count = int(comparable_target.pop("arx5_tasks"))
            initial_tasks = list(initial_adapter.get("tasks", []))
            target_tasks = list(manifest_payload["tasks"])
            can_expand = (
                args.allow_task_vocabulary_expansion
                and comparable_initial == comparable_target
                and 0 < initial_task_count < target_task_count
                and initial_tasks == target_tasks[:initial_task_count]
            )
            if not can_expand:
                raise ValueError(
                    "initial adapter architecture/task vocabulary does not match "
                    "training config"
                )
            embedding_key = "arx5_task_embedding.weight"
            source_embedding = adapter_state[embedding_key]
            target_embedding = model.adapter_state_dict()[embedding_key]
            if source_embedding.shape[0] != initial_task_count or (
                source_embedding.shape[1:] != target_embedding.shape[1:]
            ):
                raise ValueError("initial task embedding shape is inconsistent")
            expanded_embedding = target_embedding.clone()
            expanded_embedding[:initial_task_count].copy_(source_embedding)
            expanded_embedding[initial_task_count:].copy_(
                source_embedding.mean(dim=0, keepdim=True)
            )
            adapter_state = dict(adapter_state)
            adapter_state[embedding_key] = expanded_embedding
            task_vocabulary_expansion = {
                "from_tasks": initial_tasks,
                "to_tasks": target_tasks,
                "new_embedding_initialization": "mean_of_existing_task_embeddings",
            }
        model.load_adapter_state_dict(adapter_state, strict=True)
        initial_history = list(initial_adapter.get("history", []))
    if args.unfreeze_shared_temporal:
        for parameter in model.backbone.temporal.parameters():
            parameter.requires_grad_(True)
    counts = model.parameter_counts()
    if not args.unfreeze_shared_temporal and any(
        parameter.requires_grad for parameter in model.backbone.parameters()
    ):
        raise RuntimeError("retention violation: backbone parameter is trainable")

    train_data = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split="train",
        tasks=args.train_tasks,
        feature_cache_root=args.feature_cache_root,
        available_cache_only=args.available_cache_only,
        state_mode=args.state_mode,
        max_windows=args.max_train_windows,
    )
    val_data = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split="val",
        tasks=args.train_tasks,
        feature_cache_root=args.feature_cache_root,
        available_cache_only=args.available_cache_only,
        state_mode=args.state_mode,
        max_windows=args.max_val_windows,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_sampler = None
    if args.sampling_mode != "natural":
        sampling_weights = train_data.sampling_weights(args.sampling_mode)
        if task_sampling_multipliers:
            factors = torch.tensor(
                [
                    task_sampling_multipliers.get(
                        train_data.episodes[window.episode_index].task, 1.0
                    )
                    for window in train_data.windows
                ],
                dtype=torch.double,
            )
            sampling_weights = sampling_weights * factors
        if robot_sampling_multipliers:
            factors = torch.tensor(
                [
                    robot_sampling_multipliers.get(
                        train_data.episodes[window.episode_index].robot_id, 1.0
                    )
                    for window in train_data.windows
                ],
                dtype=torch.double,
            )
            sampling_weights = sampling_weights * factors
        if phase_sampling_multipliers:
            factors = torch.tensor(
                [
                    phase_sampling_multipliers.get(
                        min(
                            int(
                                (window.timestep + train_data.frame_interval)
                                / max(
                                    train_data.episodes[window.episode_index].frames - 1,
                                    1,
                                )
                                * 5
                            ),
                            4,
                        ),
                        1.0,
                    )
                    for window in train_data.windows
                ],
                dtype=torch.double,
            )
            sampling_weights = sampling_weights * factors
        sampling_weights = sampling_weights * (
            len(sampling_weights) / sampling_weights.sum()
        )
        train_sampler = WeightedRandomSampler(
            sampling_weights,
            num_samples=len(train_data),
            replacement=True,
            generator=generator,
        )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
        generator=generator,
    )
    val_workers = 0 if args.workers == 0 else max(1, args.workers // 2)
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=val_workers > 0,
    )
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    iterator = iter(train_loader)
    history = initial_history
    best_metric = (
        min(
            (row["normalized_action_mae"] for row in history),
            default=float("inf"),
        )
        if (args.output_dir / "adapter_best.pt").exists()
        else float("inf")
    )
    best_first_step_metric = (
        min(
            (row["normalized_first_joint_mae"] for row in history),
            default=float("inf"),
        )
        if (args.output_dir / "adapter_best_firststep.pt").exists()
        else float("inf")
    )
    started = time.perf_counter()
    checkpoint_template = {
        "schema": "sparseroute-wam.ei-arx5-adapter.v1",
        "ei_config": {
            "arx5_tasks": len(manifest_payload["tasks"]),
            "arx5_state_dim": 14,
            "latent_action_dim": args.latent_action_dim,
            "adapter_rank": args.adapter_rank,
            "phase_classes": 5,
        },
        "tasks": manifest_payload["tasks"],
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_model_config": checkpoint["model_config"],
        "manifest": str(args.manifest.resolve()),
        "manifest_schema": manifest_payload["schema"],
        "parameter_counts": counts,
        "retention_contract": (
            "ablation_shared_temporal_updated"
            if args.unfreeze_shared_temporal
            else "immutable_backbone_and_exact_libero_bypass"
        ),
        "unfreeze_shared_temporal": bool(args.unfreeze_shared_temporal),
        "trainable_shared_parameters": sum(
            parameter.numel()
            for parameter in model.backbone.parameters()
            if parameter.requires_grad
        ),
        "initial_adapter_checkpoint": (
            None
            if args.initial_adapter_checkpoint is None
            else str(args.initial_adapter_checkpoint.resolve())
        ),
        "task_vocabulary_expansion": task_vocabulary_expansion,
        "recommended_inference": {
            "anchor_weight": args.anchor_weight,
            "flow_steps": args.flow_steps,
            "state_mode": args.state_mode,
        },
        "training_loss_weights": {
            "flow": args.flow_loss_weight,
            "anchor": args.anchor_loss_weight,
            "first_step": args.first_step_loss_weight,
            "native_first_step": args.native_first_step_loss_weight,
            "first_gripper": args.first_gripper_loss_weight,
        },
        "sampling_mode": args.sampling_mode,
        "task_sampling_multipliers": task_sampling_multipliers,
        "robot_sampling_multipliers": robot_sampling_multipliers,
        "phase_sampling_multipliers": phase_sampling_multipliers,
    }

    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            losses = model.arx5_losses(batch)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            list(model.trainable_parameters()), 5.0
        )
        if not args.unfreeze_shared_temporal and any(
            parameter.grad is not None for parameter in model.backbone.parameters()
        ):
            raise RuntimeError("retention violation: frozen backbone received a gradient")
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            resume_payload = {
                **checkpoint_template,
                "adapter": model.adapter_state_dict(),
                "history": list(history),
                "resume_step": step,
                "evaluation_pending": True,
            }
            atomic_save(resume_payload, args.output_dir / "adapter_resume.pt")
            metrics = evaluate(
                model,
                val_loader,
                device,
                args.val_batches,
                args.flow_steps,
                args.anchor_weight,
            )
            row = {
                "step": step,
                "train_total": float(losses["total"]),
                "gradient_norm": float(gradient_norm),
                **metrics,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            payload = {
                **checkpoint_template,
                "adapter": model.adapter_state_dict(),
                "history": history,
                "resume_step": step,
                "evaluation_pending": False,
            }
            atomic_save(payload, args.output_dir / "adapter_latest.pt")
            if metrics["normalized_action_mae"] < best_metric:
                best_metric = metrics["normalized_action_mae"]
                atomic_save(payload, args.output_dir / "adapter_best.pt")
            if metrics["normalized_first_joint_mae"] < best_first_step_metric:
                best_first_step_metric = metrics["normalized_first_joint_mae"]
                atomic_save(payload, args.output_dir / "adapter_best_firststep.pt")

    final_fingerprint = backbone_fingerprint(model.backbone)
    if not args.unfreeze_shared_temporal and final_fingerprint != initial_fingerprint:
        raise RuntimeError("retention violation: backbone state changed")
    if args.unfreeze_shared_temporal and final_fingerprint == initial_fingerprint:
        raise RuntimeError("ablation failed: shared temporal fingerprint did not change")
    if args.unfreeze_shared_temporal:
        mutated_backbone = dict(checkpoint)
        mutated_backbone["model"] = {
            name: value.detach().cpu()
            for name, value in model.backbone.state_dict().items()
        }
        mutated_backbone["ablation"] = {
            "kind": "unfrozen_shared_temporal_during_arx5_adaptation",
            "initial_backbone_fingerprint": initial_fingerprint,
            "final_backbone_fingerprint": final_fingerprint,
            "steps": args.steps,
            "seed": args.seed,
        }
        atomic_save(
            mutated_backbone,
            args.output_dir / "mutated_backbone_checkpoint.pt",
        )
    summary = {
        "schema": "sparseroute-wam.ei-arx5-training-summary.v1",
        "steps": args.steps,
        "wall_seconds": time.perf_counter() - started,
        "parameter_counts": counts,
        "base_fingerprint_unchanged": final_fingerprint == initial_fingerprint,
        "initial_backbone_fingerprint": initial_fingerprint,
        "final_backbone_fingerprint": final_fingerprint,
        "unfreeze_shared_temporal": bool(args.unfreeze_shared_temporal),
        "sampling_mode": args.sampling_mode,
        "robot_sampling_multipliers": robot_sampling_multipliers,
        "phase_sampling_multipliers": phase_sampling_multipliers,
        "best_normalized_action_mae": best_metric,
        "best_normalized_first_joint_mae": best_first_step_metric,
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
