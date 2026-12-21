#!/usr/bin/env python3
"""Score learned PointRoute on two successful train-split teacher holdouts only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sparseroute_wam.models.rlbench_keypose_route import (
    RLBenchPointRoute, build_point_route_features,
)
from train_phase121_rlbench_spatial_keypose_route import relative_axis_angle


HELDOUT = {"pick_and_lift": 730007, "slide_cabinet_open": 730008}


def load_holdout(root: Path, task: str, seed: int, horizon: int, grid_size: int):
    metas = [path for path in root.glob("*/metadata.json")
             if json.loads(path.read_text()).get("task") == task
             and json.loads(path.read_text()).get("origin_train_seed") == seed]
    if len(metas) != 1:
        raise ValueError(f"exactly one heldout episode required for {task}/{seed}")
    meta = json.loads(metas[0].read_text())
    if (meta.get("teacher_final_success") is not True
            or meta.get("split") != "train"
            or meta.get("official_validation_used")
            or meta.get("sealed_test_used")):
        raise ValueError("heldout teacher provenance failed")
    traces = sorted((Path(meta["source_trace"]) / "trace").glob("step_*.npz"))
    points, states = [], []
    for trace in traces:
        with np.load(trace) as data:
            pose = np.asarray(data["ee_pose"], np.float32)
            qpos = np.asarray(data["qpos"], np.float32)
            points.append(build_point_route_features(
                data["front_rgb"], data["wrist_rgb"],
                data["front_points"], data["wrist_points"], pose[:3], grid_size,
            ))
            states.append(np.concatenate((pose, qpos[7:8])))
    points = np.stack(points)
    states = np.stack(states)
    return points[:len(states) - horizon], states


def evaluate(path: Path, root: Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("schema") not in {
        "sparseroute-wam.rlbench-point-route.v2",
        "sparseroute-wam.rlbench-point-route.v3",
    }:
        raise ValueError(f"unsupported route checkpoint: {path}")
    if checkpoint.get("progress_condition"):
        raise ValueError("holdout scorer expects an observation-only 8D route")
    tasks = list(checkpoint["tasks"])
    horizon = int(checkpoint["horizon"])
    route = RLBenchPointRoute(
        int(checkpoint["state_dim"]), len(tasks), int(checkpoint["rank"]),
        int(checkpoint["point_width"]), int(checkpoint["queries"]),
        gripper_steps=int(checkpoint["gripper_steps"]),
    ).to(device)
    route.load_state_dict(checkpoint["route"], strict=True)
    route.eval()
    mean = np.asarray(checkpoint["target_mean"], np.float32)
    std = np.asarray(checkpoint["target_std"], np.float32)
    per_task = {}
    for task, seed in HELDOUT.items():
        ti = tasks.index(task)
        points, states = load_holdout(root, task, seed, horizon,
                                      int(checkpoint["point_grid_size"]))
        with torch.inference_mode():
            predictions = []
            for start in range(0, len(points), 16):
                point_batch = torch.from_numpy(points[start:start + 16]).to(device)
                state_batch = torch.from_numpy(
                    states[start:start + len(point_batch)]
                ).to(device)
                task_batch = torch.full((len(point_batch),), ti, dtype=torch.long,
                                        device=device)
                predictions.append(route(point_batch, state_batch, task_batch).cpu().numpy())
        predicted = np.concatenate(predictions)
        predicted_pose = predicted[:, :6] * std[ti] + mean[ti]
        target_pose = np.zeros_like(predicted_pose)
        target_pose[:, :3] = states[horizon:, :3] - states[:-horizon, :3]
        for index in range(len(target_pose)):
            target_pose[index, 3:6] = relative_axis_angle(
                states[index, 3:7], states[index + horizon, 3:7]
            )
        target_gripper = np.stack([
            states[offset:offset + len(target_pose), 7] >= 0.5
            for offset in range(1, horizon + 1)
        ], axis=1)
        predicted_gripper = predicted[:, 6:6 + horizon] >= 0
        per_task[task] = {
            "windows": len(target_pose),
            "translation_mae_m": float(np.abs(predicted_pose[:, :3] - target_pose[:, :3]).mean()),
            "rotation_mae_rad": float(np.abs(predicted_pose[:, 3:6] - target_pose[:, 3:6]).mean()),
            "gripper_accuracy": float((predicted_gripper == target_gripper).mean()),
            "gripper_transition_recall": float((predicted_gripper[target_gripper !=
                (states[:len(target_pose), 7:8] >= 0.5)] == target_gripper[target_gripper !=
                (states[:len(target_pose), 7:8] >= 0.5)]).mean())
                if np.any(target_gripper != (states[:len(target_pose), 7:8] >= 0.5)) else None,
        }
    return {"checkpoint": str(path), "per_task": per_task,
            "translation_macro_mae_m": float(np.mean([
                row["translation_mae_m"] for row in per_task.values()
            ])), "teacher_holdout_is_train_split": True,
            "official_validation_used": False, "sealed_test_used": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports = [evaluate(path, args.teacher_root, device) for path in args.checkpoint]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
