"""Compare action and world-dynamics gripper heads on held-out RLBench demos."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch


def make_model(checkpoint: dict, backbone: torch.nn.Module) -> RLBenchIsolatedSparseRouteWAM:
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        backbone,
        rlbench_tasks=config["rlbench_tasks"],
        rlbench_state_dim=config["rlbench_state_dim"],
        latent_action_dim=config["latent_action_dim"],
        adapter_rank=config["adapter_rank"],
        spatial_grid_size=config["spatial_grid_size"],
        spatial_encoder_kind=config["spatial_encoder_kind"],
        highres_query_grid_size=int(config.get("highres_query_grid_size", 0)),
        task_action_rank=config["task_action_rank"],
        isolated_action_rank=int(config.get("isolated_action_rank", 0)),
        isolated_action_max_delta=float(config.get("isolated_action_max_delta", 2.0)),
        action_tempo_hidden=int(config.get("action_tempo_hidden", 0)),
        action_tempo_mean_xyz=config.get("action_tempo_mean_xyz"),
        action_tempo_std_xyz=config.get("action_tempo_std_xyz"),
        action_residual_hidden=int(config.get("action_residual_hidden", 0)),
        action_residual_mean_xyz=config.get("action_residual_mean_xyz"),
        action_residual_std_xyz=config.get("action_residual_std_xyz"),
        action_residual_max_m=float(config.get("action_residual_max_m", 0.025)),
        goal_direction_hidden=int(config.get("goal_direction_hidden", 0)),
        goal_residual_hidden=int(config.get("goal_residual_hidden", 0)),
        goal_residual_std_xyz=config.get("goal_residual_std_xyz"),
        goal_residual_max_m=float(config.get("goal_residual_max_m", 0.025)),
        goal_task_route_rank=int(config.get("goal_task_route_rank", 0)),
        goal_task_route_hidden=int(config.get("goal_task_route_hidden", 64)),
        goal_task_route_std_xyz=config.get("goal_task_route_std_xyz"),
        goal_task_route_max_m=float(config.get("goal_task_route_max_m", 0.04)),
        goal_task_route_gripper=bool(config.get("goal_task_route_gripper", False)),
        goal_task_route_max_gripper_logit=float(config.get("goal_task_route_max_gripper_logit", 8.0)),
    ).cuda().eval()
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    if checkpoint.get("local_waypoint_probe") is not None:
        model.attach_local_waypoint_probe(checkpoint["local_waypoint_probe"])
    return model


def metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float | int]:
    prediction = logits >= 0
    opened = targets >= 0.5
    closed = ~opened
    return {
        "n": int(targets.numel()),
        "closed_targets": int(closed.sum()),
        "predicted_closed": int((~prediction).sum()),
        "accuracy": float((prediction == opened).float().mean()),
        "closed_recall": float((~prediction)[closed].float().mean()) if bool(closed.any()) else float("nan"),
        "open_recall": float(prediction[opened].float().mean()) if bool(opened.any()) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--highres-spatial-cache-root", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--contextual-origin-min-index", type=int, default=None)
    parser.add_argument("--contextual-origin-max-index", type=int, default=None)
    parser.add_argument("--all-windows", action="store_true")
    parser.add_argument("--per-task-windows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.per_task_windows, args.batch_size) < 1:
        raise ValueError("window count and batch size must be positive")
    if (args.contextual_origin_min_index is None) != (args.contextual_origin_max_index is None):
        raise ValueError("contextual origin bounds must be given together")
    if args.contextual_origin_min_index is not None and not (
        args.split == "train" and 0 <= args.contextual_origin_min_index <= args.contextual_origin_max_index <= 63
    ):
        raise ValueError("contextual origins must be train episode indices 0..63")
    torch.set_num_threads(4)
    checkpoint = load_torch(args.adapter)
    grid = int(checkpoint["ei_config"].get("highres_query_grid_size", 0))
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split=args.split, tasks=args.tasks,
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=grid,
    )
    by_task: dict[str, list[int]] = defaultdict(list)
    for index, window in enumerate(data.windows):
        episode = data.episodes[window.episode_index]
        if args.contextual_origin_min_index is not None:
            origin = (episode.episode_index - 3000) // 16
            if not (episode.min_training_timestep > 0
                    and args.contextual_origin_min_index <= origin <= args.contextual_origin_max_index
                    and window.timestep >= episode.min_training_timestep):
                continue
        by_task[episode.task].append(index)
    chosen: dict[str, list[int]] = {}
    for task in args.tasks:
        available = by_task[task]
        if not available:
            raise RuntimeError(f"no selection windows for {task}")
        if args.all_windows:
            chosen[task] = available
        else:
            positions = np.linspace(0, len(available) - 1,
                                    min(args.per_task_windows, len(available)), dtype=int)
            chosen[task] = [available[int(position)] for position in positions]
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    output = {
        "split": "selection_episodes_64_to_71" if args.split == "val" else "train_source_contextual_holdout",
        "contextual_origin_range": (
            [args.contextual_origin_min_index, args.contextual_origin_max_index]
            if args.contextual_origin_min_index is not None else None
        ),
        "tasks": {},
    }
    with torch.no_grad():
        for task, indices in chosen.items():
            action_logits, world_logits, targets = [], [], []
            xyz_errors_mm, rotation_errors_deg = [], []
            for start in range(0, len(indices), args.batch_size):
                samples = [data[index] for index in indices[start:start + args.batch_size]]
                batch = {
                    key: torch.stack([sample[key] for sample in samples]).cuda()
                    for key, value in samples[0].items()
                    if isinstance(value, torch.Tensor)
                }
                action = model.sample_rlbench_actions(batch, anchor_weight=1.0)
                predicted_native = data.normalizer.denormalize_actions(
                    action.cpu().numpy()
                )[:, 0]
                target_native = data.normalizer.denormalize_actions(
                    batch["future_actions"].cpu().numpy()
                )[:, 0]
                xyz_errors_mm.extend(
                    (np.linalg.norm(predicted_native[:, :3] - target_native[:, :3], axis=1)
                     * 1000.0).tolist()
                )
                rotation_errors_deg.extend(
                    (np.linalg.norm(predicted_native[:, 3:6] - target_native[:, 3:6], axis=1)
                     * (180.0 / np.pi)).tolist()
                )
                context = model.encode_rlbench_context(batch)
                anchor_latent = model._anchor_latent(context, batch["task_index"])
                world = model.predict_rlbench_world(context, anchor_latent)
                action_logits.append(action[..., 6].cpu())
                world_logits.append(world["gripper_prediction"].cpu())
                targets.append(batch["future_actions"][..., 6].cpu())
            action_logit = torch.cat(action_logits)
            world_logit = torch.cat(world_logits)
            target = torch.cat(targets)
            output["tasks"][task] = {
                "first_step_xyz_error_mean_mm": float(np.mean(xyz_errors_mm)),
                "first_step_xyz_error_p90_mm": float(np.quantile(xyz_errors_mm, 0.9)),
                "first_step_rotation_vector_error_mean_deg": float(np.mean(rotation_errors_deg)),
                "action_first": metrics(action_logit[:, 0], target[:, 0]),
                "world_first": metrics(world_logit[:, 0], target[:, 0]),
                "action_all_horizons": metrics(action_logit, target),
                "world_all_horizons": metrics(world_logit, target),
            }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
