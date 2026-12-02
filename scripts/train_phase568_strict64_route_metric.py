#!/usr/bin/env python3
"""Fit a tiny route metric with strict 0--63 optimization and 64--71 selection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_rlbench_sparse_route_metric import (
    BLEND_GRID,
    augment,
    initial_scene_feature,
    train_model,
)


TASKS = (
    "close_box", "close_microwave", "plug_charger_in_power_supply",
    "toilet_seat_down", "take_umbrella_out_of_umbrella_stand",
    "put_umbrella_in_umbrella_stand", "slide_cabinet_open", "close_fridge",
    "pick_and_lift", "open_box", "open_microwave", "unplug_charger",
    "toilet_seat_up", "open_fridge",
)
OPTIMIZATION = np.arange(64, dtype=np.int64)
SELECTION = np.arange(64, 72, dtype=np.int64)


def resample(values: np.ndarray, points: int = 32) -> np.ndarray:
    source = np.asarray(values)
    if len(source) == 1:
        return np.repeat(source, points, axis=0)
    locations = np.linspace(0, len(source) - 1, points)
    indices = np.rint(locations).astype(np.int64).clip(0, len(source) - 1)
    return source[indices]


def load_task(root: Path, task: str, grid: int, variants: int, seed: int) -> dict:
    paths = sorted(
        (root / task).glob("variation*/episode*.npz"),
        key=lambda path: int(path.stem[len("episode"):]),
    )
    paths = [path for path in paths if int(path.stem[len("episode"):]) <= 71]
    if len(paths) != 72:
        raise RuntimeError(f"expected episodes 0--71 for {task}, found {len(paths)}")
    bases, queries, labels, descriptors = [], [], [], []
    for episode_index, path in enumerate(paths):
        with np.load(path) as episode:
            front = np.asarray(episode["front_rgb"])
            wrist = np.asarray(episode["wrist_rgb"])
            pose = np.asarray(episode["ee_pose"], dtype=np.float32)
            gripper = np.asarray(episode["gripper"], dtype=np.float32).reshape(-1)
            length = min(len(front), len(wrist), len(pose), len(gripper))
            front, wrist, pose, gripper = (
                front[:length], wrist[:length], pose[:length], gripper[:length]
            )
            bases.append(initial_scene_feature(front[0], wrist[0], grid))
            sampled_pose = resample(pose)
            sampled_gripper = resample(gripper[:, None])[:, 0]
            quaternion = sampled_pose[:, 3:7]
            quaternion /= np.maximum(np.linalg.norm(quaternion, axis=1, keepdims=True), 1e-8)
            descriptors.append({
                "position": sampled_pose[:, :3].astype(np.float32),
                "quaternion": quaternion.astype(np.float32),
                "gripper": (sampled_gripper >= 0.5).astype(np.float32),
            })
            frame_ids = sorted({0, min(1, length - 1), min(2, length - 1)})
            for frame_id in frame_ids:
                queries.append(initial_scene_feature(front[frame_id], wrist[frame_id], grid))
                labels.append(episode_index)
                for variant in range(variants):
                    rng = np.random.default_rng(seed + episode_index * 1009 + frame_id * 37 + variant)
                    queries.append(initial_scene_feature(
                        augment(front[frame_id], rng),
                        augment(wrist[frame_id], rng),
                        grid,
                    ))
                    labels.append(episode_index)
    return {
        "paths": [str(path) for path in paths],
        "base": np.stack(bases).astype(np.float32),
        "query": np.stack(queries).astype(np.float32),
        "label": np.asarray(labels, dtype=np.int64),
        "descriptor": descriptors,
    }


def trajectory_cost(selection: list[dict], train: list[dict]) -> np.ndarray:
    costs = np.zeros((len(selection), len(train)), dtype=np.float32)
    for row, target in enumerate(selection):
        for column, candidate in enumerate(train):
            position = np.linalg.norm(
                target["position"] - candidate["position"], axis=1
            ).mean()
            dots = np.abs(np.sum(
                target["quaternion"] * candidate["quaternion"], axis=1
            )).clip(0.0, 1.0)
            orientation = (2.0 * np.arccos(dots)).mean()
            gripper = np.not_equal(
                target["gripper"], candidate["gripper"]
            ).mean()
            costs[row, column] = position + 0.02 * orientation + 0.01 * gripper
    return costs


@torch.no_grad()
def selection_metrics(model, datasets: list[dict], device: torch.device) -> dict:
    by_alpha = {f"{alpha:.2f}": [] for alpha in BLEND_GRID}
    per_task = {f"{alpha:.2f}": {} for alpha in BLEND_GRID}
    for task_index, data in enumerate(datasets):
        raw_base = torch.from_numpy(data["base"][OPTIMIZATION]).to(device)
        raw_query = torch.from_numpy(data["base"][SELECTION]).to(device)
        baseline = F.normalize(raw_query, dim=-1) @ F.normalize(raw_base, dim=-1).T
        learned = model(raw_query, task_index) @ model(raw_base, task_index).T
        costs = trajectory_cost(
            [data["descriptor"][index] for index in SELECTION],
            [data["descriptor"][index] for index in OPTIMIZATION],
        )
        oracle = costs.min(axis=1)
        for alpha in BLEND_GRID:
            key = f"{alpha:.2f}"
            scores = (1.0 - alpha) * baseline + alpha * learned
            chosen = scores.argmax(dim=1).cpu().numpy()
            selected = costs[np.arange(len(SELECTION)), chosen]
            regret = selected - oracle
            row = {
                "mean_trajectory_cost": float(selected.mean()),
                "mean_oracle_cost": float(oracle.mean()),
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
                "oracle_route_rate": float((chosen == costs.argmin(axis=1)).mean()),
            }
            per_task[key][TASKS[task_index]] = row
            by_alpha[key].extend(float(value) for value in regret)
    return {
        key: {
            "macro_mean_regret": float(np.mean(values)),
            "macro_median_regret": float(np.median(values)),
            "per_task": per_task[key],
        }
        for key, values in by_alpha.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--augmentations", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260920, 20260921, 20260922])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    datasets = [
        load_task(args.trajectory_root, task, args.grid_size, args.augmentations, args.seeds[0])
        for task in TASKS
    ]
    candidates = []
    models = {}
    for seed in args.seeds:
        model = train_model(
            datasets, OPTIMIZATION, args.output_dim, args.steps,
            args.batch_size, args.learning_rate, seed, device,
        )
        metrics = selection_metrics(model, datasets, device)
        selected_alpha = min(
            metrics,
            key=lambda key: (
                metrics[key]["macro_mean_regret"],
                metrics[key]["macro_median_regret"],
                float(key),
            ),
        )
        candidates.append({
            "seed": seed,
            "selected_blend_alpha": float(selected_alpha),
            "selected_metrics": metrics[selected_alpha],
            "by_alpha": metrics,
        })
        models[seed] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(json.dumps(candidates[-1]), flush=True)
    selected = min(
        candidates,
        key=lambda row: (
            row["selected_metrics"]["macro_mean_regret"],
            row["selected_metrics"]["macro_median_regret"],
            row["selected_blend_alpha"],
            row["seed"],
        ),
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-strict64-sparse-route-metric.v3",
        "model": models[selected["seed"]],
        "config": {
            "input_dim": int(datasets[0]["base"].shape[1]),
            "output_dim": args.output_dim,
            "tasks": list(TASKS),
            "grid_size": args.grid_size,
            "selected_blend_alpha": selected["selected_blend_alpha"],
            "selected_seed": selected["seed"],
        },
        "contract": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "development_used": False,
            "validation_used": False,
            "sealed_test_used": False,
            "selection_objective": "minimum action-trajectory regret against the nearest optimization route",
        },
        "selection": {"candidates": candidates, "selected": selected},
        "parameter_count": int(sum(value.numel() for value in models[selected["seed"]].values())),
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = dict(payload); summary.pop("model")
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
