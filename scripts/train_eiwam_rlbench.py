#!/usr/bin/env python3
"""Train the isolated RLBench route while preserving the shared WAM body."""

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
from torch.utils.data import DataLoader, WeightedRandomSampler

from sparseroute_wam.data import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import (
    backbone_fingerprint,
    build_backbone,
    file_sha256,
    load_torch,
)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def counterfactual_pose_loss(
    model: RLBenchIsolatedSparseRouteWAM,
    batch: dict,
    state_std: torch.Tensor,
    action_std: torch.Tensor,
    perturb_std_m: float,
    perturb_clip_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Relabel a small current-EE displacement toward the same next EE pose.

    This uses only training-window action/state labels. The first target action is
    a Cartesian displacement, so shifting the current EE by delta changes the
    corrective action by exactly -delta. Images are left untouched; keep the
    displacement small enough that this is a local proprioceptive augmentation.
    """
    delta_m = torch.randn_like(batch["robot_state"][:, -1, :3]) * perturb_std_m
    delta_m = delta_m.clamp(-perturb_clip_m, perturb_clip_m)
    perturbed = dict(batch)
    state = batch["robot_state"].clone()
    state[:, -1, :3] += delta_m / state_std
    perturbed["robot_state"] = state
    def predict_first_xyz(input_batch: dict) -> torch.Tensor:
        context = model.encode_rlbench_context(input_batch)
        anchor = model._anchor_latent(context, input_batch["task_index"])
        prediction, _ = model._apply_action_tempo(
            context, model.rlbench_action_codec.decode(anchor)
        )
        prediction, _ = model._apply_action_residual(context, prediction)
        prediction, _ = model._apply_goal_residual(context, prediction)
        prediction, _, _ = model._apply_goal_task_route(
            context, prediction, input_batch["task_index"]
        )
        prediction, _ = model._apply_isolated_action_residual(
            context, prediction, input_batch["task_index"]
        )
        return prediction[:, 0, :3]

    prediction = predict_first_xyz(perturbed)
    target = batch["future_actions"][:, 0, :3] - delta_m / action_std
    # Supervise the *change* in action, not only its absolute target. This
    # prevents the model from reducing position loss by shifting the intercept
    # while retaining the wrong-sign closed-loop state response.
    response_error = prediction - predict_first_xyz(batch) + delta_m / action_std
    return (
        F.smooth_l1_loss(prediction, target),
        (prediction - target).abs().mean(),
        F.smooth_l1_loss(response_error, torch.zeros_like(response_error)),
        response_error.abs().mean(),
    )


@torch.no_grad()
def evaluate(
    model: RLBenchIsolatedSparseRouteWAM,
    loader: DataLoader,
    device: torch.device,
    maximum_batches: int,
    flow_steps: int,
    anchor_weight: float,
    selection_balanced_gripper_weight: float = 0.0,
    counterfactual_pose_weight: float = 0.0,
    counterfactual_response_weight: float = 0.0,
    counterfactual_pose_std_m: float = 0.0,
    counterfactual_pose_clip_m: float = 0.0,
    state_std: torch.Tensor | None = None,
    action_std: torch.Tensor | None = None,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    continuous_errors = []
    first_errors = []
    gripper_correct = []
    gripper_predicted = []
    gripper_targets = []
    task_correct: dict[str, list[torch.Tensor]] = {}
    task_predictions: dict[str, list[torch.Tensor]] = {}
    task_targets: dict[str, list[torch.Tensor]] = {}
    task_first_errors: dict[str, list[torch.Tensor]] = {}
    samples = 0
    counterfactual_errors = []
    response_errors = []
    for batch_index, raw in enumerate(loader):
        if batch_index >= maximum_batches:
            break
        batch = move_batch(raw, device)
        losses = model.rlbench_losses(batch)
        batch_size = int(batch["future_actions"].shape[0])
        for name, value in losses.items():
            if value.ndim == 0:
                totals[name] = totals.get(name, 0.0) + float(value) * batch_size
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(20260901 + batch_index)
            predicted = model.sample_rlbench_actions(
                batch, steps=flow_steps, anchor_weight=anchor_weight
            )
        target = batch["future_actions"]
        continuous_errors.append((predicted[..., :6] - target[..., :6]).abs().cpu())
        first_errors.append((predicted[:, 0, :6] - target[:, 0, :6]).abs().cpu())
        if counterfactual_pose_weight or counterfactual_response_weight:
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(20261001 + batch_index)
                _, error, _, response_error = counterfactual_pose_loss(
                    model, batch, state_std, action_std,
                    counterfactual_pose_std_m, counterfactual_pose_clip_m,
                )
            counterfactual_errors.append((float(error), batch_size))
            response_errors.append((float(response_error), batch_size))
        # RLBench encodes 1 as open and 0 as closed.
        predicted_open = (predicted[..., 6] >= 0).cpu()
        target_open = (target[..., 6] >= 0.5).cpu()
        correct = (predicted_open == target_open).float()
        gripper_correct.append(correct)
        gripper_predicted.append(predicted_open)
        gripper_targets.append(target_open)
        for offset, task in enumerate(raw["task"]):
            task_name = str(task)
            task_correct.setdefault(task_name, []).append(correct[offset])
            task_predictions.setdefault(task_name, []).append(predicted_open[offset])
            task_targets.setdefault(task_name, []).append(target_open[offset])
            task_first_errors.setdefault(task_name, []).append(
                (predicted[offset, 0, :6] - target[offset, 0, :6]).abs().cpu()
            )
        samples += batch_size
    if not samples:
        raise RuntimeError("RLBench validation loader produced no samples")
    continuous = torch.cat(continuous_errors)
    first = torch.cat(first_errors)
    gripper = torch.cat(gripper_correct)
    predicted_open = torch.cat(gripper_predicted)
    target_open = torch.cat(gripper_targets)
    def recall(prediction: torch.Tensor, target: torch.Tensor, state: bool) -> float:
        mask = target == state
        return float((prediction[mask] == state).float().mean()) if bool(mask.any()) else float("nan")
    task_balanced = []
    for task_name in task_predictions:
        prediction = torch.stack(task_predictions[task_name])
        target = torch.stack(task_targets[task_name])
        recalls = [recall(prediction, target, state) for state in (False, True)]
        task_balanced.append(float(np.nanmean(recalls)))
    metrics = {f"loss_{name}": value / samples for name, value in totals.items()}
    metrics.update({
        "samples": samples,
        "normalized_continuous_mae": float(continuous.mean()),
        "normalized_first_step_mae": float(first.mean()),
        "normalized_continuous_p95": float(torch.quantile(continuous, 0.95)),
        "gripper_accuracy": float(gripper.mean()),
        "task_macro_gripper_accuracy": float(np.mean([
            torch.cat(values).float().mean().item() for values in task_correct.values()
        ])),
        "task_macro_gripper_balanced_accuracy": float(np.mean(task_balanced)),
        "per_task_normalized_first_step_mae": {
            name: float(torch.stack(values).mean())
            for name, values in task_first_errors.items()
        },
        "gripper_closed_recall_by_horizon": [
            recall(predicted_open[:, horizon], target_open[:, horizon], False)
            for horizon in range(target_open.shape[1])
        ],
        "gripper_open_recall_by_horizon": [
            recall(predicted_open[:, horizon], target_open[:, horizon], True)
            for horizon in range(target_open.shape[1])
        ],
    })
    metrics["selection_score"] = (
        metrics["normalized_first_step_mae"]
        + 0.25 * (1.0 - metrics["task_macro_gripper_accuracy"])
        + selection_balanced_gripper_weight * (
            1.0 - metrics["task_macro_gripper_balanced_accuracy"]
        )
    )
    if counterfactual_pose_weight or counterfactual_response_weight:
        metrics["counterfactual_xyz_mae"] = sum(
            value * count for value, count in counterfactual_errors
        ) / samples
        metrics["counterfactual_response_mae"] = sum(
            value * count for value, count in response_errors
        ) / samples
        metrics["selection_score"] += (
            counterfactual_pose_weight * metrics["counterfactual_xyz_mae"]
            + counterfactual_response_weight * metrics["counterfactual_response_mae"]
        )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-adapter-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-rank", type=int, default=16)
    parser.add_argument("--latent-action-dim", type=int, default=16)
    parser.add_argument("--task-action-rank", type=int, default=0)
    parser.add_argument("--isolated-action-rank", type=int, default=0)
    parser.add_argument("--isolated-action-max-delta", type=float, default=2.0)
    parser.add_argument("--isolated-action-only", action="store_true")
    parser.add_argument("--action-tempo-hidden", type=int, default=0)
    parser.add_argument("--action-tempo-only", action="store_true")
    parser.add_argument("--action-tempo-prior-weight", type=float, default=0.0)
    parser.add_argument("--action-residual-hidden", type=int, default=0)
    parser.add_argument("--action-residual-only", action="store_true")
    parser.add_argument("--action-residual-max-m", type=float, default=0.025)
    parser.add_argument("--action-residual-prior-weight", type=float, default=0.0)
    parser.add_argument("--goal-probe-checkpoint", type=Path, default=None)
    parser.add_argument("--local-waypoint-probe-checkpoint", type=Path, default=None)
    parser.add_argument("--goal-direction-hidden", type=int, default=0)
    parser.add_argument("--goal-residual-hidden", type=int, default=0)
    parser.add_argument("--goal-residual-only", action="store_true")
    parser.add_argument("--goal-residual-max-m", type=float, default=0.025)
    parser.add_argument("--goal-residual-prior-weight", type=float, default=0.0)
    parser.add_argument("--goal-task-route-rank", type=int, default=0)
    parser.add_argument("--goal-task-route-hidden", type=int, default=64)
    parser.add_argument("--goal-task-route-only", action="store_true")
    parser.add_argument("--goal-task-route-up-only", action="store_true")
    parser.add_argument("--goal-task-route-max-m", type=float, default=0.04)
    parser.add_argument("--goal-task-route-gripper", action="store_true")
    parser.add_argument("--goal-task-route-max-gripper-logit", type=float, default=8.0)
    parser.add_argument("--goal-task-route-prior-weight", type=float, default=0.0)
    parser.add_argument("--highres-query-grid-size", type=int, default=0)
    parser.add_argument("--highres-spatial-cache-root", type=Path, default=None)
    parser.add_argument("--highres-query-only", action="store_true")
    parser.add_argument("--contextual-recovery-sample-boost", type=float, default=1.0)
    parser.add_argument("--teacher-distillation-sample-boost", type=float, default=1.0)
    parser.add_argument("--contextual-handoff-boost", type=float, default=1.0)
    parser.add_argument("--contextual-handoff-steps", type=int, default=5)
    parser.add_argument(
        "--contextual-sampling-fraction", type=float, default=None,
        help="Fix the probability mass of train-only contextual recovery windows.",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--task-action-only",
        action="store_true",
        help="Freeze the existing RLBench adapter and train only the new task-action route.",
    )
    parser.add_argument(
        "--task-action-up-only",
        action="store_true",
        help=(
            "Freeze the shared task-action projection and train only task-indexed "
            "output factors; with a one-task dataset this is exactly task isolated."
        ),
    )
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--flow-loss-weight", type=float, default=1.0)
    parser.add_argument("--anchor-loss-weight", type=float, default=0.5)
    parser.add_argument("--first-step-loss-weight", type=float, default=1.0)
    parser.add_argument("--first-gripper-loss-weight", type=float, default=2.0)
    parser.add_argument("--all-step-gripper-loss-weight", type=float, default=0.0)
    parser.add_argument("--selection-balanced-gripper-weight", type=float, default=0.0)
    parser.add_argument("--counterfactual-pose-loss-weight", type=float, default=0.0)
    parser.add_argument("--selection-counterfactual-pose-weight", type=float, default=0.0)
    parser.add_argument("--counterfactual-response-loss-weight", type=float, default=0.0)
    parser.add_argument("--selection-counterfactual-response-weight", type=float, default=0.0)
    parser.add_argument("--counterfactual-pose-std-m", type=float, default=0.003)
    parser.add_argument("--counterfactual-pose-clip-m", type=float, default=0.008)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument(
        "--save-eval-checkpoints", action="store_true",
        help="Keep each evaluated adapter for independent train-only recovery diagnostics.",
    )
    parser.add_argument("--val-batches", type=int, default=100)
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--max-val-windows", type=int, default=None)
    parser.add_argument("--feature-cache-root", type=Path, default=None)
    parser.add_argument("--spatial-cache-root", type=Path, default=None)
    parser.add_argument("--spatial-grid-size", type=int, default=0)
    parser.add_argument(
        "--spatial-encoder-kind",
        choices=["flat", "query_attention", "flat_plus_query"],
        default="flat",
    )
    parser.add_argument(
        "--spatial-warmup-steps",
        type=int,
        default=0,
        help="Train only rlbench_spatial_* parameters for this many initial steps.",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=[
            "natural", "task-balanced", "task-phase-balanced",
            "task-phase-source-balanced",
        ],
        default="task-balanced",
    )
    parser.add_argument(
        "--dataset-tasks",
        nargs="+",
        default=None,
        help=(
            "optional manifest task subset used for optimization and model "
            "selection while preserving the full checkpoint vocabulary"
        ),
    )
    parser.add_argument("--allow-incomplete-pilot", action="store_true")
    parser.add_argument("--seed", type=int, default=20260901)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.val_batches, args.cpu_threads) < 1:
        raise ValueError("training sizes must be positive")
    if not 0.0 <= args.anchor_weight <= 1.0:
        raise ValueError("anchor weight must be in [0,1]")
    if min(
        args.all_step_gripper_loss_weight, args.selection_balanced_gripper_weight,
        args.counterfactual_pose_loss_weight, args.selection_counterfactual_pose_weight,
        args.counterfactual_response_loss_weight, args.selection_counterfactual_response_weight,
        args.counterfactual_pose_std_m, args.counterfactual_pose_clip_m,
    ) < 0:
        raise ValueError("loss weights and perturbation distances must be nonnegative")
    if (args.counterfactual_pose_loss_weight or args.selection_counterfactual_pose_weight
            or args.counterfactual_response_loss_weight or args.selection_counterfactual_response_weight) and not (
        0 < args.counterfactual_pose_std_m <= args.counterfactual_pose_clip_m
    ):
        raise ValueError("counterfactual pose std/clip must be positive and ordered")
    if args.spatial_grid_size < 0:
        raise ValueError("spatial grid size cannot be negative")
    if args.task_action_rank < 0:
        raise ValueError("task action rank cannot be negative")
    if args.action_tempo_hidden < 0 or args.action_tempo_prior_weight < 0:
        raise ValueError("action tempo architecture/prior must be nonnegative")
    if args.highres_query_grid_size < 0:
        raise ValueError("high-resolution query grid size must be nonnegative")
    if (args.highres_spatial_cache_root is None) != (args.highres_query_grid_size == 0):
        raise ValueError("high-resolution cache and query grid must be configured together")
    if args.highres_query_only and args.highres_query_grid_size <= 0:
        raise ValueError("high-resolution-only training requires the new query branch")
    if (
        args.action_residual_hidden < 0
        or args.action_residual_max_m <= 0
        or args.action_residual_prior_weight < 0
    ):
        raise ValueError("invalid action residual architecture/prior")
    if args.contextual_recovery_sample_boost <= 0:
        raise ValueError("contextual recovery sample boost must be positive")
    if args.teacher_distillation_sample_boost <= 0:
        raise ValueError("teacher distillation sample boost must be positive")
    if args.contextual_handoff_boost < 1 or args.contextual_handoff_steps < 1:
        raise ValueError("contextual handoff sampling requires boost >= 1 and positive steps")
    if args.contextual_handoff_boost != 1 and args.sampling_mode == "natural":
        raise ValueError("contextual handoff boost requires weighted sampling")
    if args.action_tempo_only and args.action_tempo_hidden <= 0:
        raise ValueError("action-tempo-only training requires a positive hidden width")
    if args.action_residual_only and args.action_residual_hidden <= 0:
        raise ValueError("action-residual-only training requires a positive hidden width")
    if min(args.goal_direction_hidden, args.goal_residual_hidden) < 0 or args.goal_residual_max_m <= 0 or args.goal_residual_prior_weight < 0:
        raise ValueError("invalid goal-conditioned residual architecture/prior")
    if args.goal_residual_hidden and (args.goal_direction_hidden <= 0 or args.goal_probe_checkpoint is None):
        raise ValueError("goal residual requires a trained direction probe")
    if args.goal_probe_checkpoint is not None and args.initial_adapter_checkpoint is None:
        raise ValueError("goal probe requires its matching initial policy adapter")
    if args.goal_residual_only and args.goal_residual_hidden <= 0:
        raise ValueError("goal-residual-only training requires a positive hidden width")
    if args.goal_task_route_rank < 0 or args.goal_task_route_hidden <= 0 or args.goal_task_route_max_m <= 0 or args.goal_task_route_prior_weight < 0:
        raise ValueError("invalid goal task-route architecture/prior")
    if args.local_waypoint_probe_checkpoint is not None and args.goal_task_route_rank <= 0:
        raise ValueError("local waypoint probe requires a learned sparse goal route")
    if args.goal_task_route_gripper and (args.goal_task_route_rank <= 0 or args.goal_task_route_max_gripper_logit <= 0):
        raise ValueError("goal task-route gripper requires a positive rank and logit bound")
    if args.goal_task_route_rank and (
        args.goal_direction_hidden <= 0
        or (args.goal_probe_checkpoint is None and args.initial_adapter_checkpoint is None)
    ):
        raise ValueError("goal task route requires a trained direction probe or an initial adapter containing one")
    if args.goal_task_route_only and (args.goal_task_route_rank <= 0 or args.dataset_tasks is None or args.weight_decay != 0):
        raise ValueError("isolated goal task-route training requires a route, task subset, and zero weight decay")
    if args.goal_task_route_up_only and (
        args.goal_task_route_rank <= 0 or args.dataset_tasks is None
        or args.weight_decay != 0 or args.initial_adapter_checkpoint is None
    ):
        raise ValueError("route-up-only training requires an existing route, task subset, and zero weight decay")
    if args.task_action_only and args.task_action_rank <= 0:
        raise ValueError("task-action-only training requires a positive task action rank")
    if args.task_action_up_only and args.task_action_rank <= 0:
        raise ValueError("task-action-up-only training requires a positive task action rank")
    if args.isolated_action_rank < 0 or args.isolated_action_max_delta <= 0:
        raise ValueError("invalid task-isolated action residual settings")
    if args.isolated_action_only and (
        args.isolated_action_rank <= 0 or args.dataset_tasks is None
        or args.weight_decay != 0
    ):
        raise ValueError("isolated action training needs a rank, task subset and zero weight decay")
    if args.contextual_sampling_fraction is not None and not (
        0 < args.contextual_sampling_fraction < 1
    ):
        raise ValueError("contextual sampling fraction must be strictly between zero and one")
    if sum((args.task_action_only, args.task_action_up_only, args.action_tempo_only,
            args.action_residual_only, args.highres_query_only,
            args.goal_residual_only, args.goal_task_route_only,
            args.goal_task_route_up_only, args.isolated_action_only)) > 1:
        raise ValueError("adapter-only training modes are mutually exclusive")
    if args.task_action_up_only and args.dataset_tasks is None:
        raise ValueError("task-action-up-only training requires an explicit task subset")
    if args.task_action_up_only and args.weight_decay != 0:
        raise ValueError("isolated task-action training requires zero weight decay to preserve other task rows")
    if not 0 <= args.spatial_warmup_steps <= args.steps:
        raise ValueError("spatial warmup must be within the configured training steps")
    if args.spatial_warmup_steps and args.spatial_grid_size <= 0:
        raise ValueError("spatial warmup requires a positive spatial grid size")
    if (args.spatial_cache_root is None) != (args.spatial_grid_size == 0):
        raise ValueError(
            "--spatial-cache-root and positive --spatial-grid-size must be configured together"
        )
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported RLBench EI-WAM manifest")
    if not manifest.get("collection_complete") and not args.allow_incomplete_pilot:
        raise ValueError("formal training requires a complete MT15 collection")
    train_coverage = {item["task"] for item in manifest["episodes"] if item["split"] == "train"}
    val_coverage = {item["task"] for item in manifest["episodes"] if item["split"] == "val"}
    required = set(manifest["tasks"])
    dataset_tasks = (
        tuple(manifest["tasks"])
        if args.dataset_tasks is None
        else tuple(dict.fromkeys(args.dataset_tasks))
    )
    unknown_dataset_tasks = set(dataset_tasks) - required
    if unknown_dataset_tasks:
        raise ValueError(
            f"dataset tasks are absent from manifest: {sorted(unknown_dataset_tasks)}"
        )
    state_representation = str(manifest.get("state_representation", "joint_gripper"))
    persistent_initial_frame = bool(manifest.get("persistent_initial_frame", False))
    if state_representation not in {"joint_gripper", "ee_pose_gripper"}:
        raise ValueError("unsupported RLBench state representation in manifest")
    if (train_coverage != required or val_coverage != required) and not args.allow_incomplete_pilot:
        raise ValueError("formal training requires train and validation coverage for all MT15 tasks")

    checkpoint = load_torch(args.base_checkpoint)
    backbone = build_backbone(checkpoint)
    initial_fingerprint = backbone_fingerprint(backbone)
    model = RLBenchIsolatedSparseRouteWAM(
        backbone,
        rlbench_tasks=len(manifest["tasks"]),
        rlbench_state_dim=8,
        latent_action_dim=args.latent_action_dim,
        adapter_rank=args.adapter_rank,
        spatial_grid_size=args.spatial_grid_size,
        spatial_encoder_kind=args.spatial_encoder_kind,
        highres_query_grid_size=args.highres_query_grid_size,
        task_action_rank=args.task_action_rank,
        isolated_action_rank=args.isolated_action_rank,
        isolated_action_max_delta=args.isolated_action_max_delta,
        action_tempo_hidden=args.action_tempo_hidden,
        action_tempo_mean_xyz=(
            tuple(manifest["normalization"]["train"]["action_mean"][:3])
            if args.action_tempo_hidden else None
        ),
        action_tempo_std_xyz=(
            tuple(manifest["normalization"]["train"]["action_std"][:3])
            if args.action_tempo_hidden else None
        ),
        action_residual_hidden=args.action_residual_hidden,
        action_residual_mean_xyz=(
            tuple(manifest["normalization"]["train"]["action_mean"][:3])
            if args.action_residual_hidden else None
        ),
        action_residual_std_xyz=(
            tuple(manifest["normalization"]["train"]["action_std"][:3])
            if args.action_residual_hidden else None
        ),
        action_residual_max_m=args.action_residual_max_m,
        goal_direction_hidden=args.goal_direction_hidden,
        goal_residual_hidden=args.goal_residual_hidden,
        goal_residual_std_xyz=(
            tuple(manifest["normalization"]["train"]["action_std"][:3])
            if args.goal_residual_hidden else None
        ),
        goal_residual_max_m=args.goal_residual_max_m,
        goal_task_route_rank=args.goal_task_route_rank,
        goal_task_route_hidden=args.goal_task_route_hidden,
        goal_task_route_std_xyz=(
            tuple(manifest["normalization"]["train"]["action_std"][:3])
            if args.goal_task_route_rank else None
        ),
        goal_task_route_max_m=args.goal_task_route_max_m,
        goal_task_route_gripper=args.goal_task_route_gripper,
        goal_task_route_max_gripper_logit=args.goal_task_route_max_gripper_logit,
    ).to(device)
    model.rlbench_flow_loss_weight = args.flow_loss_weight
    model.rlbench_anchor_loss_weight = args.anchor_loss_weight
    model.rlbench_first_step_loss_weight = args.first_step_loss_weight
    model.rlbench_first_gripper_loss_weight = args.first_gripper_loss_weight
    model.rlbench_all_step_gripper_loss_weight = args.all_step_gripper_loss_weight
    model.rlbench_action_tempo_prior_weight = args.action_tempo_prior_weight
    model.rlbench_action_residual_prior_weight = args.action_residual_prior_weight
    model.rlbench_goal_residual_prior_weight = args.goal_residual_prior_weight
    model.rlbench_goal_task_route_prior_weight = args.goal_task_route_prior_weight
    base_sha = file_sha256(args.base_checkpoint)
    history = []
    expanding_highres_query = False
    inherited_goal_probe_checkpoint = None
    initial = None
    if args.initial_adapter_checkpoint is not None:
        initial = load_torch(args.initial_adapter_checkpoint)
        inherited_goal_probe_checkpoint = initial.get("training_schedule", {}).get("goal_probe_checkpoint")
        if initial.get("base_checkpoint_sha256") != base_sha:
            raise ValueError("RLBench adapter/base checkpoint SHA256 mismatch")
        expected_core = {
            "rlbench_tasks": len(manifest["tasks"]), "rlbench_state_dim": 8,
            "latent_action_dim": args.latent_action_dim, "adapter_rank": args.adapter_rank,
            "phase_classes": 5,
        }
        initial_config = dict(initial.get("ei_config", {}))
        initial_spatial = int(initial_config.pop("spatial_grid_size", 0))
        initial_spatial_encoder_kind = str(
            initial_config.pop("spatial_encoder_kind", "flat")
        )
        initial_task_action_rank = int(initial_config.pop("task_action_rank", 0))
        initial_isolated_action_rank = int(initial_config.pop("isolated_action_rank", 0))
        initial_isolated_action_max_delta = float(
            initial_config.pop("isolated_action_max_delta", 2.0)
        )
        initial_highres_query_grid_size = int(
            initial_config.pop("highres_query_grid_size", 0)
        )
        initial_action_tempo_hidden = int(initial_config.pop("action_tempo_hidden", 0))
        initial_tempo_mean = initial_config.pop("action_tempo_mean_xyz", None)
        initial_tempo_std = initial_config.pop("action_tempo_std_xyz", None)
        initial_action_residual_hidden = int(initial_config.pop("action_residual_hidden", 0))
        initial_action_residual_max_m = float(
            initial_config.pop("action_residual_max_m", 0.025)
        )
        initial_residual_mean = initial_config.pop("action_residual_mean_xyz", None)
        initial_residual_std = initial_config.pop("action_residual_std_xyz", None)
        initial_goal_direction_hidden = int(initial_config.pop("goal_direction_hidden", 0))
        if args.goal_task_route_rank and args.goal_probe_checkpoint is None and (
            initial_goal_direction_hidden <= 0
            or not initial.get("training_schedule", {}).get("goal_probe_checkpoint")
        ):
            raise ValueError("initial RLBench adapter does not certify a trained direction probe")
        initial_goal_residual_hidden = int(initial_config.pop("goal_residual_hidden", 0))
        initial_goal_residual_std = initial_config.pop("goal_residual_std_xyz", None)
        initial_goal_residual_max_m = float(initial_config.pop("goal_residual_max_m", 0.025))
        initial_goal_task_route_rank = int(initial_config.pop("goal_task_route_rank", 0))
        initial_goal_task_route_hidden = int(initial_config.pop("goal_task_route_hidden", 64))
        initial_goal_task_route_std = initial_config.pop("goal_task_route_std_xyz", None)
        initial_goal_task_route_max_m = float(initial_config.pop("goal_task_route_max_m", 0.04))
        initial_goal_task_route_gripper = bool(initial_config.pop("goal_task_route_gripper", False))
        initial_goal_task_route_max_gripper_logit = float(
            initial_config.pop("goal_task_route_max_gripper_logit", 8.0)
        )
        if args.goal_task_route_up_only and (
            initial_goal_task_route_rank != args.goal_task_route_rank
            or initial_goal_task_route_gripper != args.goal_task_route_gripper
        ):
            raise ValueError("route-up-only training must inherit its trained route architecture")
        if initial_action_tempo_hidden:
            expected_stats = manifest["normalization"]["train"]
            if (
                list(initial_tempo_mean) != list(expected_stats["action_mean"][:3])
                or list(initial_tempo_std) != list(expected_stats["action_std"][:3])
            ):
                raise ValueError("action tempo normalization differs from frozen train statistics")
        if initial_action_residual_hidden:
            expected_stats = manifest["normalization"]["train"]
            if (
                list(initial_residual_mean) != list(expected_stats["action_mean"][:3])
                or list(initial_residual_std) != list(expected_stats["action_std"][:3])
                or initial_action_residual_max_m != args.action_residual_max_m
            ):
                raise ValueError("action residual settings differ from frozen train statistics")
        if initial_goal_residual_hidden and (
            list(initial_goal_residual_std) != list(manifest["normalization"]["train"]["action_std"][:3])
            or initial_goal_residual_max_m != args.goal_residual_max_m
        ):
            raise ValueError("goal residual settings differ from frozen train statistics")
        if initial_goal_task_route_rank and (
            initial_goal_task_route_hidden != args.goal_task_route_hidden
            or list(initial_goal_task_route_std) != list(manifest["normalization"]["train"]["action_std"][:3])
            or initial_goal_task_route_max_m != args.goal_task_route_max_m
            or (initial_goal_task_route_gripper and (
                not args.goal_task_route_gripper
                or initial_goal_task_route_max_gripper_logit != args.goal_task_route_max_gripper_logit
            ))
        ):
            raise ValueError("goal task-route settings differ from frozen train statistics")
        initial_state_representation = str(
            initial_config.pop("state_representation", "joint_gripper")
        )
        initial_persistent_initial_frame = bool(
            initial_config.pop("persistent_initial_frame", False)
        )
        if initial_config != expected_core or initial.get("tasks") != manifest["tasks"]:
            raise ValueError("initial RLBench adapter architecture/task vocabulary mismatch")
        if (
            initial_spatial not in {0, args.spatial_grid_size}
            and initial_spatial_encoder_kind == args.spatial_encoder_kind
        ):
            raise ValueError("initial RLBench adapter spatial architecture mismatch")
        expanding_spatial = initial_spatial == 0 and args.spatial_grid_size > 0
        expanding_task_action = (
            initial_task_action_rank == 0 and args.task_action_rank > 0
        )
        if initial_task_action_rank not in {0, args.task_action_rank}:
            raise ValueError("initial RLBench task-action architecture mismatch")
        expanding_isolated_action = (
            initial_isolated_action_rank == 0 and args.isolated_action_rank > 0
        )
        if initial_isolated_action_rank not in {0, args.isolated_action_rank} or (
            initial_isolated_action_rank > 0
            and initial_isolated_action_max_delta != args.isolated_action_max_delta
        ):
            raise ValueError("initial RLBench isolated-action architecture mismatch")
        expanding_action_tempo = (
            initial_action_tempo_hidden == 0 and args.action_tempo_hidden > 0
        )
        expanding_highres_query = (
            initial_highres_query_grid_size == 0 and args.highres_query_grid_size > 0
        )
        if initial_highres_query_grid_size not in {0, args.highres_query_grid_size}:
            raise ValueError("initial RLBench high-resolution query architecture mismatch")
        expanding_action_residual = (
            initial_action_residual_hidden == 0 and args.action_residual_hidden > 0
        )
        expanding_goal = (
            (initial_goal_direction_hidden == 0 and args.goal_direction_hidden > 0)
            or (initial_goal_residual_hidden == 0 and args.goal_residual_hidden > 0)
            or (initial_goal_task_route_rank == 0 and args.goal_task_route_rank > 0)
            or (not initial_goal_task_route_gripper and args.goal_task_route_gripper)
        )
        if initial_action_tempo_hidden not in {0, args.action_tempo_hidden}:
            raise ValueError("initial RLBench action-tempo architecture mismatch")
        if initial_action_residual_hidden not in {0, args.action_residual_hidden}:
            raise ValueError("initial RLBench action-residual architecture mismatch")
        if initial_goal_direction_hidden not in {0, args.goal_direction_hidden} or initial_goal_residual_hidden not in {0, args.goal_residual_hidden}:
            raise ValueError("initial RLBench goal-residual architecture mismatch")
        if initial_goal_task_route_rank not in {0, args.goal_task_route_rank}:
            raise ValueError("initial RLBench goal task-route architecture mismatch")
        changing_spatial_encoder = (
            initial_spatial_encoder_kind != args.spatial_encoder_kind
        )
        expanding_spatial_query = (
            initial_spatial_encoder_kind == "flat"
            and args.spatial_encoder_kind == "flat_plus_query"
        )
        changing_state = initial_state_representation != state_representation
        changing_temporal_memory = (
            initial_persistent_initial_frame != persistent_initial_frame
        )
        adapter = dict(initial["adapter"])
        if changing_state:
            adapter = {
                name: value for name, value in adapter.items()
                if not name.startswith("rlbench_state_adapter.")
            }
        if changing_spatial_encoder and not expanding_spatial_query:
            if (
                initial_spatial_encoder_kind == "flat_plus_query"
                and args.spatial_encoder_kind == "query_attention"
            ):
                # The convolutional query path is resolution-independent.
                # Preserve its learned weights while dropping only the flat
                # spatial path, which is absent from query_attention.
                adapter = {
                    name: value for name, value in adapter.items()
                    if not (
                        name.startswith("rlbench_spatial_adapter.")
                        or name in {"rlbench_spatial_gate", "rlbench_spatial_norm.weight",
                                    "rlbench_spatial_norm.bias"}
                    )
                }
            else:
                adapter = {
                    name: value for name, value in adapter.items()
                    if not name.startswith("rlbench_spatial_")
                }
        model.load_adapter_state_dict(
            adapter,
            strict=not (
                expanding_spatial or changing_state or changing_spatial_encoder
                or expanding_task_action or expanding_action_tempo
                or expanding_isolated_action
                or expanding_action_residual or expanding_highres_query or expanding_goal
            ),
        )
        if expanding_highres_query:
            for part in (
                "stem", "token", "condition", "time_embedding",
                "view_embedding", "output",
            ):
                getattr(model, "rlbench_highres_query_" + part).load_state_dict(
                    getattr(model, "rlbench_spatial_query_" + part).state_dict()
                )
        if args.goal_probe_checkpoint is not None:
            probe_checkpoint = load_torch(args.goal_probe_checkpoint)
            if (
                probe_checkpoint.get("schema") != "sparseroute-wam.rlbench-goal-direction-probe.v1"
                or probe_checkpoint.get("test_data_used") is not False
                or Path(probe_checkpoint.get("policy_adapter", "")).resolve()
                != args.initial_adapter_checkpoint.resolve()
            ):
                raise ValueError("goal probe does not match the frozen initial policy")
            model.rlbench_goal_direction_probe.load_state_dict(probe_checkpoint["probe"])
        history = [] if (
            expanding_spatial or changing_state or changing_temporal_memory
            or changing_spatial_encoder or expanding_task_action or expanding_action_tempo
            or expanding_isolated_action
            or expanding_action_residual or expanding_highres_query or expanding_goal
        ) else list(initial.get("history", []))
        if args.dataset_tasks is not None:
            history = []
        if (
            args.all_step_gripper_loss_weight or args.selection_balanced_gripper_weight
            or args.counterfactual_pose_loss_weight
            or args.selection_counterfactual_pose_weight
            or args.counterfactual_response_loss_weight
            or args.selection_counterfactual_response_weight
        ):
            # Scores under the revised objective are not comparable with the
            # initial checkpoint's first-step-only model selection history.
            history = []
    local_waypoint_payload = (
        load_torch(args.local_waypoint_probe_checkpoint)
        if args.local_waypoint_probe_checkpoint is not None
        else initial.get("local_waypoint_probe") if initial is not None else None
    )
    if local_waypoint_payload is not None:
        if not set(local_waypoint_payload.get("tasks", [])) <= set(manifest["tasks"]):
            raise ValueError("local waypoint probe task vocabulary is incompatible")
        model.attach_local_waypoint_probe(local_waypoint_payload)
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("retention violation: shared backbone is trainable")
    if args.action_tempo_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name.startswith("rlbench_action_tempo."))
    elif args.highres_query_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name.startswith("rlbench_highres_query_"))
    elif args.action_residual_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name.startswith("rlbench_action_residual."))
    elif args.goal_residual_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name.startswith("rlbench_goal_action_residual."))
    elif args.goal_task_route_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(
                    name.startswith("rlbench_goal_task_route_feature.")
                    or name == "rlbench_goal_task_route_up"
                    or (args.goal_task_route_gripper and name == "rlbench_goal_task_route_gripper_up")
                )
    elif args.goal_task_route_up_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(
                    name == "rlbench_goal_task_route_up"
                    or (args.goal_task_route_gripper and name == "rlbench_goal_task_route_gripper_up")
                )
    elif args.task_action_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name.startswith("rlbench_task_action_"))
    elif args.task_action_up_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name == "rlbench_task_action_up")
    elif args.isolated_action_only:
        for name, parameter in model.named_parameters():
            if name.startswith("rlbench_"):
                parameter.requires_grad_(name in {
                    "rlbench_isolated_action_down", "rlbench_isolated_action_up",
                })
    frozen_task_rows = (
        model.rlbench_task_action_up.detach().cpu().clone()
        if args.task_action_up_only else None
    )
    frozen_isolated_down_rows = (
        model.rlbench_isolated_action_down.detach().cpu().clone()
        if args.isolated_action_only else None
    )
    frozen_isolated_up_rows = (
        model.rlbench_isolated_action_up.detach().cpu().clone()
        if args.isolated_action_only else None
    )
    frozen_goal_route_rows = (
        model.rlbench_goal_task_route_up.detach().cpu().clone()
        if args.goal_task_route_only or args.goal_task_route_up_only else None
    )
    frozen_goal_gripper_rows = (
        model.rlbench_goal_task_route_gripper_up.detach().cpu().clone()
        if (args.goal_task_route_only or args.goal_task_route_up_only) and args.goal_task_route_gripper else None
    )
    frozen_goal_route_feature = (
        {name: value.detach().cpu().clone()
         for name, value in model.rlbench_goal_task_route_feature.state_dict().items()}
        if args.goal_task_route_up_only else None
    )

    train_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=dataset_tasks,
        max_windows=args.max_train_windows,
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=args.spatial_grid_size,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=args.highres_query_grid_size,
    )
    val_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=dataset_tasks,
        max_windows=args.max_val_windows,
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=args.spatial_grid_size,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=args.highres_query_grid_size,
    )
    if (
        args.counterfactual_pose_loss_weight or args.selection_counterfactual_pose_weight
        or args.counterfactual_response_loss_weight or args.selection_counterfactual_response_weight
    ) and state_representation != "ee_pose_gripper":
        raise ValueError("counterfactual pose supervision requires EE-pose state")
    state_std = torch.tensor(train_data.normalizer.state_std[:3], device=device)
    action_std = torch.tensor(train_data.normalizer.action_std[:3], device=device)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    if args.sampling_mode != "natural" or args.contextual_sampling_fraction is not None:
        sampling_weights = (
            train_data.sampling_weights(args.sampling_mode)
            if args.sampling_mode != "natural"
            else torch.ones(len(train_data.windows), dtype=torch.double)
        )
        if args.contextual_recovery_sample_boost != 1.0:
            sampling_weights *= torch.tensor(
                [
                    args.contextual_recovery_sample_boost
                    if train_data.episodes[window.episode_index].episode_index >= 3000
                    else 1.0
                    for window in train_data.windows
                ], dtype=torch.double,
            )
        if args.teacher_distillation_sample_boost != 1.0:
            sampling_weights *= torch.tensor(
                [
                    args.teacher_distillation_sample_boost
                    if train_data.episodes[window.episode_index].episode_index >= 6000
                    else 1.0
                    for window in train_data.windows
                ], dtype=torch.double,
            )
        if args.contextual_handoff_boost != 1.0:
            sampling_weights *= torch.tensor(
                [
                    args.contextual_handoff_boost
                    if (
                        train_data.episodes[window.episode_index].episode_index >= 3000
                        and window.timestep < (
                            train_data.episodes[window.episode_index].min_training_timestep
                            + args.contextual_handoff_steps
                        )
                    ) else 1.0
                    for window in train_data.windows
                ], dtype=torch.double,
            )
        if args.contextual_sampling_fraction is not None:
            contextual = torch.tensor([
                train_data.episodes[window.episode_index].episode_index >= 3000
                for window in train_data.windows
            ], dtype=torch.bool)
            contextual_mass = sampling_weights[contextual].sum()
            original_mass = sampling_weights[~contextual].sum()
            if contextual_mass <= 0 or original_mass <= 0:
                raise ValueError("fixed recovery fraction requires both contextual and original windows")
            sampling_weights[contextual] *= (
                args.contextual_sampling_fraction / contextual_mass
            )
            sampling_weights[~contextual] *= (
                (1.0 - args.contextual_sampling_fraction) / original_mass
            )
        sampler = WeightedRandomSampler(
            sampling_weights,
            num_samples=len(train_data), replacement=True, generator=generator,
        )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=True,
        persistent_workers=args.workers > 0, generator=generator,
    )
    val_workers = max(1, args.workers // 2) if args.workers else 0
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, num_workers=val_workers,
        pin_memory=device.type == "cuda", persistent_workers=val_workers > 0,
    )
    adapter_parameters = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith("rlbench_") and parameter.requires_grad
    ]
    warmup_prefix = (
        "rlbench_spatial_query_"
        if args.spatial_encoder_kind == "flat_plus_query"
        else "rlbench_spatial_"
    )
    warmup_frozen_parameters = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith("rlbench_")
        and not name.startswith(warmup_prefix)
        and parameter.requires_grad
    ]
    counts = model.parameter_counts()
    counts["task_action_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_task_action_") and parameter.requires_grad
    )
    counts["isolated_action_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_isolated_action_") and parameter.requires_grad
    )
    counts["action_tempo_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_action_tempo.") and parameter.requires_grad
    )
    counts["action_residual_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_action_residual.") and parameter.requires_grad
    )
    counts["highres_query_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_highres_query_") and parameter.requires_grad
    )
    counts["goal_residual_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_goal_action_residual.") and parameter.requires_grad
    )
    counts["goal_task_route_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith("rlbench_goal_task_route_") and parameter.requires_grad
    )
    counts["spatial_warmup_trainable"] = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if name.startswith(warmup_prefix) and parameter.requires_grad
    )
    if args.spatial_warmup_steps:
        for parameter in warmup_frozen_parameters:
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        adapter_parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    iterator = iter(train_loader)
    best = min((row.get("selection_score", float("inf")) for row in history), default=float("inf"))
    checkpoint_template = {
        "schema": "sparseroute-wam.ei-rlbench-adapter.v1",
        "benchmark_protocol": "RLBench MT15_V1",
        "formal": bool(manifest.get("collection_complete")),
        "test_data_used": False,
        "ei_config": {
            "rlbench_tasks": len(manifest["tasks"]), "rlbench_state_dim": 8,
            "latent_action_dim": args.latent_action_dim, "adapter_rank": args.adapter_rank,
            "phase_classes": 5, "spatial_grid_size": args.spatial_grid_size,
            "spatial_encoder_kind": args.spatial_encoder_kind,
            "highres_query_grid_size": args.highres_query_grid_size,
            "task_action_rank": args.task_action_rank,
            "isolated_action_rank": args.isolated_action_rank,
            "isolated_action_max_delta": args.isolated_action_max_delta,
            "action_tempo_hidden": args.action_tempo_hidden,
            **({
                "action_tempo_mean_xyz": manifest["normalization"]["train"]["action_mean"][:3],
                "action_tempo_std_xyz": manifest["normalization"]["train"]["action_std"][:3],
            } if args.action_tempo_hidden else {}),
            "action_residual_hidden": args.action_residual_hidden,
            **({
                "action_residual_mean_xyz": manifest["normalization"]["train"]["action_mean"][:3],
                "action_residual_std_xyz": manifest["normalization"]["train"]["action_std"][:3],
                "action_residual_max_m": args.action_residual_max_m,
            } if args.action_residual_hidden else {}),
            "goal_direction_hidden": args.goal_direction_hidden,
            "goal_residual_hidden": args.goal_residual_hidden,
            **({
                "goal_residual_std_xyz": manifest["normalization"]["train"]["action_std"][:3],
                "goal_residual_max_m": args.goal_residual_max_m,
            } if args.goal_residual_hidden else {}),
            "goal_task_route_rank": args.goal_task_route_rank,
            "goal_task_route_gripper": args.goal_task_route_gripper,
            "goal_task_route_max_gripper_logit": args.goal_task_route_max_gripper_logit,
            **({
                "goal_task_route_hidden": args.goal_task_route_hidden,
                "goal_task_route_std_xyz": manifest["normalization"]["train"]["action_std"][:3],
                "goal_task_route_max_m": args.goal_task_route_max_m,
            } if args.goal_task_route_rank else {}),
            "state_representation": state_representation,
            "persistent_initial_frame": persistent_initial_frame,
        },
        "training_schedule": {
            "spatial_warmup_steps": args.spatial_warmup_steps,
            "task_action_only": args.task_action_only,
            "task_action_up_only": args.task_action_up_only,
            "isolated_action_only": args.isolated_action_only,
            "action_tempo_only": args.action_tempo_only,
            "action_tempo_prior_weight": args.action_tempo_prior_weight,
            "action_residual_only": args.action_residual_only,
            "goal_residual_only": args.goal_residual_only,
            "goal_probe_checkpoint": (
                str(args.goal_probe_checkpoint.resolve()) if args.goal_probe_checkpoint
                else inherited_goal_probe_checkpoint
            ),
            "goal_residual_prior_weight": args.goal_residual_prior_weight,
            "goal_task_route_only": args.goal_task_route_only,
            "goal_task_route_up_only": args.goal_task_route_up_only,
            "goal_task_route_gripper": args.goal_task_route_gripper,
            "goal_task_route_prior_weight": args.goal_task_route_prior_weight,
            "highres_query_only": args.highres_query_only,
            "highres_query_initialization": (
                "copied_from_loaded_spatial_query" if expanding_highres_query
                else "checkpoint_or_random"
            ),
            "action_residual_prior_weight": args.action_residual_prior_weight,
            "contextual_recovery_sample_boost": args.contextual_recovery_sample_boost,
            "teacher_distillation_sample_boost": args.teacher_distillation_sample_boost,
            "contextual_handoff_boost": args.contextual_handoff_boost,
            "contextual_handoff_steps": args.contextual_handoff_steps,
            "contextual_sampling_fraction": args.contextual_sampling_fraction,
            "total_steps": args.steps,
            "dataset_tasks": list(dataset_tasks),
            "all_step_gripper_loss_weight": args.all_step_gripper_loss_weight,
            "selection_balanced_gripper_weight": args.selection_balanced_gripper_weight,
            "counterfactual_pose_loss_weight": args.counterfactual_pose_loss_weight,
            "selection_counterfactual_pose_weight": args.selection_counterfactual_pose_weight,
            "counterfactual_response_loss_weight": args.counterfactual_response_loss_weight,
            "selection_counterfactual_response_weight": args.selection_counterfactual_response_weight,
            "counterfactual_pose_std_m": args.counterfactual_pose_std_m,
            "counterfactual_pose_clip_m": args.counterfactual_pose_clip_m,
        },
        "tasks": manifest["tasks"],
        **({"local_waypoint_probe": local_waypoint_payload}
           if local_waypoint_payload is not None else {}),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_checkpoint_sha256": base_sha,
        "base_model_config": checkpoint["model_config"],
        "manifest": str(args.manifest.resolve()),
        "parameter_counts": counts,
        "retention_contract": "immutable_shared_backbone_and_rlbench_prefixed_adapter_only",
        "recommended_inference": {"anchor_weight": args.anchor_weight, "flow_steps": args.flow_steps},
    }
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        if args.spatial_warmup_steps and step == args.spatial_warmup_steps + 1:
            for parameter in warmup_frozen_parameters:
                parameter.requires_grad_(True)
            print(
                json.dumps({
                    "event": "spatial_warmup_complete",
                    "step": step - 1,
                    "unfrozen_rlbench_parameters": len(warmup_frozen_parameters),
                }),
                flush=True,
            )
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            losses = model.rlbench_losses(batch)
            if args.counterfactual_pose_loss_weight or args.counterfactual_response_loss_weight:
                pose_loss, _, response_loss, _ = counterfactual_pose_loss(
                    model, batch, state_std, action_std,
                    args.counterfactual_pose_std_m, args.counterfactual_pose_clip_m,
                )
                losses["total"] = (
                    losses["total"] + args.counterfactual_pose_loss_weight * pose_loss
                    + args.counterfactual_response_loss_weight * response_loss
                )
                losses["counterfactual_pose"] = pose_loss
                losses["counterfactual_response"] = response_loss
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()), 5.0)
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("retention violation: shared backbone received a gradient")
        scaler.step(optimizer); scaler.update()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(
                model, val_loader, device, args.val_batches, args.flow_steps,
                args.anchor_weight, args.selection_balanced_gripper_weight,
                args.selection_counterfactual_pose_weight,
                args.selection_counterfactual_response_weight,
                args.counterfactual_pose_std_m, args.counterfactual_pose_clip_m,
                state_std, action_std,
            )
            row = {"step": step, "train_total": float(losses["total"]), "gradient_norm": float(gradient_norm), **metrics}
            history.append(row); print(json.dumps(row), flush=True)
            payload = {**checkpoint_template, "adapter": model.adapter_state_dict(), "history": history, "step": step}
            atomic_save(payload, args.output_dir / "adapter_latest.pt")
            if args.save_eval_checkpoints:
                atomic_save(payload, args.output_dir / f"adapter_step{step:06d}.pt")
            if metrics["selection_score"] < best:
                best = metrics["selection_score"]
                atomic_save(payload, args.output_dir / "adapter_best.pt")
    if backbone_fingerprint(model.backbone) != initial_fingerprint:
        raise RuntimeError("retention violation: shared backbone state changed")
    if frozen_goal_route_feature is not None and any(
        not torch.equal(value, model.rlbench_goal_task_route_feature.state_dict()[name].detach().cpu())
        for name, value in frozen_goal_route_feature.items()
    ):
        raise RuntimeError("retention violation: inherited sparse-route feature changed")
    if frozen_task_rows is not None:
        selected_task_indices = {manifest["tasks"].index(task) for task in dataset_tasks}
        final_rows = model.rlbench_task_action_up.detach().cpu()
        if any(
            not torch.equal(frozen_task_rows[index], final_rows[index])
            for index in range(len(manifest["tasks"])) if index not in selected_task_indices
        ):
            raise RuntimeError("retention violation: unrelated task-action route changed")
    if frozen_isolated_down_rows is not None:
        selected_task_indices = {manifest["tasks"].index(task) for task in dataset_tasks}
        for name, original, final in (
            ("down", frozen_isolated_down_rows, model.rlbench_isolated_action_down.detach().cpu()),
            ("up", frozen_isolated_up_rows, model.rlbench_isolated_action_up.detach().cpu()),
        ):
            if any(
                not torch.equal(original[index], final[index])
                for index in range(len(manifest["tasks"]))
                if index not in selected_task_indices
            ):
                raise RuntimeError(f"retention violation: unrelated isolated-action {name} row changed")
    if frozen_goal_route_rows is not None:
        selected_task_indices = {manifest["tasks"].index(task) for task in dataset_tasks}
        final_rows = model.rlbench_goal_task_route_up.detach().cpu()
        if any(
            not torch.equal(frozen_goal_route_rows[index], final_rows[index])
            for index in range(len(manifest["tasks"])) if index not in selected_task_indices
        ):
            raise RuntimeError("retention violation: unrelated goal task route changed")
    if frozen_goal_gripper_rows is not None:
        selected_task_indices = {manifest["tasks"].index(task) for task in dataset_tasks}
        final_gripper_rows = model.rlbench_goal_task_route_gripper_up.detach().cpu()
        if any(
            not torch.equal(frozen_goal_gripper_rows[index], final_gripper_rows[index])
            for index in range(len(manifest["tasks"])) if index not in selected_task_indices
        ):
            raise RuntimeError("retention violation: unrelated goal gripper route changed")
    summary = {
        "schema": "sparseroute-wam.ei-rlbench-training-summary.v1",
        "formal": bool(manifest.get("collection_complete")),
        "steps": args.steps, "wall_seconds": time.perf_counter() - started,
        "parameter_counts": counts, "base_fingerprint_unchanged": True,
        "best_selection_score": best, "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
