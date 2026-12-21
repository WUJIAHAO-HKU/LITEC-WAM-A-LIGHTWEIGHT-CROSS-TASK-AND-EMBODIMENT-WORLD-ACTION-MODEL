"""Verify a learned task route leaves all other RLBench actions unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_rlbench import build_backbone, load_torch


def policy(base: Path, checkpoint: dict, device: torch.device):
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(load_torch(base)),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        highres_query_grid_size=int(config.get("highres_query_grid_size", 0)),
        task_action_rank=int(config.get("task_action_rank", 0)),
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
    ).to(device)
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    if checkpoint.get("local_waypoint_probe") is not None:
        model.attach_local_waypoint_probe(checkpoint["local_waypoint_probe"])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--old-adapter", type=Path, required=True)
    parser.add_argument("--new-adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--adapted-task", action="append", required=True)
    parser.add_argument(
        "--route-kind", choices=("goal", "task-action-up", "isolated-action"),
        default="goal",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old = load_torch(args.old_adapter)
    new = load_torch(args.new_adapter)
    adapted_tasks = set(args.adapted_task)
    if old["tasks"] != new["tasks"] or not adapted_tasks <= set(old["tasks"]):
        raise ValueError("checkpoint vocabularies or adapted task differ")
    adapted_indices = {old["tasks"].index(task) for task in adapted_tasks}
    changed_old_keys = [key for key, value in old["adapter"].items()
                        if key in new["adapter"] and not torch.equal(value, new["adapter"][key])]
    if args.route_kind == "goal":
        route_trainable = lambda key: (
            key.startswith("rlbench_goal_task_route_feature.")
            or key in {"rlbench_goal_task_route_up", "rlbench_goal_task_route_gripper_up"}
        )
    elif args.route_kind == "task-action-up":
        route_trainable = lambda key: key == "rlbench_task_action_up"
    else:
        route_trainable = lambda key: key in {
            "rlbench_isolated_action_down", "rlbench_isolated_action_up",
        }
    unexpected_changes = [key for key in changed_old_keys if not route_trainable(key)]
    allowed_new = lambda key: (
        route_trainable(key)
        or (args.route_kind == "goal" and (
            key.startswith("rlbench_goal_direction_probe.")
            or key == "rlbench_goal_task_route_std_xyz"
        ))
    )
    unexpected_added = [key for key in new["adapter"] if key not in old["adapter"]
                        and not allowed_new(key)]
    removed = [key for key in old["adapter"] if key not in new["adapter"]]
    if unexpected_changes or unexpected_added or removed:
        raise RuntimeError(f"non-route adapter parameters changed: "
                           f"{unexpected_changes}, added={unexpected_added}, removed={removed}")
    route_key = {
        "goal": "rlbench_goal_task_route_up",
        "task-action-up": "rlbench_task_action_up",
        "isolated-action": "rlbench_isolated_action_up",
    }[args.route_kind]
    route = new["adapter"][route_key]
    old_route = old["adapter"].get(route_key)
    changed_route_rows = [
        index for index in range(route.shape[0])
        if not torch.equal(old_route[index], route[index])
    ] if old_route is not None else [
        index for index in range(route.shape[0])
        if bool(torch.any(route[index] != 0))
    ]
    if set(changed_route_rows) != adapted_indices:
        raise RuntimeError(f"unexpected active task route rows: {changed_route_rows}")
    if old_route is not None and any(
        not torch.equal(old_route[index], route[index])
        for index in range(route.shape[0]) if index not in adapted_indices
    ):
        raise RuntimeError("non-adapted XYZ route rows changed")
    if args.route_kind == "isolated-action":
        old_down = old["adapter"].get("rlbench_isolated_action_down")
        new_down = new["adapter"]["rlbench_isolated_action_down"]
        if old_down is not None and any(
            not torch.equal(old_down[index], new_down[index])
            for index in range(new_down.shape[0]) if index not in adapted_indices
        ):
            raise RuntimeError("non-adapted isolated-action down rows changed")
    gripper_route = (
        new["adapter"].get("rlbench_goal_task_route_gripper_up")
        if args.route_kind == "goal" else None
    )
    if gripper_route is not None:
        old_gripper_route = old["adapter"].get("rlbench_goal_task_route_gripper_up")
        changed_gripper_rows = [
            index for index in range(gripper_route.shape[0])
            if not torch.equal(old_gripper_route[index], gripper_route[index])
        ] if old_gripper_route is not None else [
            index for index in range(gripper_route.shape[0])
            if bool(torch.any(gripper_route[index] != 0))
        ]
        if set(changed_gripper_rows) != adapted_indices:
            raise RuntimeError(f"unexpected active gripper route rows: {changed_gripper_rows}")
        if old_gripper_route is not None and any(
            not torch.equal(old_gripper_route[index], gripper_route[index])
            for index in range(gripper_route.shape[0]) if index not in adapted_indices
        ):
            raise RuntimeError("non-adapted gripper route rows changed")
    original = policy(args.base_checkpoint, old, device)
    adapted = policy(args.base_checkpoint, new, device)
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    first_indices = {}
    for index, window in enumerate(data.windows):
        task = data.episodes[window.episode_index].task
        first_indices.setdefault(task, index)
    differences = {}
    with torch.no_grad():
        for task, index in first_indices.items():
            if task in adapted_tasks:
                continue
            raw = data[index]
            batch = {key: value.unsqueeze(0).to(device) for key, value in raw.items()
                     if isinstance(value, torch.Tensor)}
            old_action = original.sample_rlbench_actions(batch, anchor_weight=1.0)
            new_action = adapted.sample_rlbench_actions(batch, anchor_weight=1.0)
            differences[task] = float((old_action - new_action).abs().max())
    if len(differences) != len(old["tasks"]) - len(adapted_tasks) or any(value != 0 for value in differences.values()):
        raise RuntimeError(f"non-adapted actions changed: {differences}")
    print(json.dumps({"adapted_tasks": sorted(adapted_tasks),
                      "unchanged_tasks": len(differences),
                      "max_abs_action_difference": max(differences.values()),
                      "changed_existing_adapter_keys": changed_old_keys,
                      "active_route_rows": changed_route_rows}, indent=2))


if __name__ == "__main__":
    main()
