#!/usr/bin/env python3
"""Collect exact Plug socket/final-insertion supervision on train-only resets."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
sys.path[:0] = [str(RL_ROOT / "controlvla_eval"), str(RL_ROOT / "rlbench_upstream")]

from run_rlbench_eval import make_observation_config, task_class  # noqa: E402
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa: E402
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa: E402
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa: E402
from rlbench.environment import Environment  # noqa: E402
from pyrep.objects.object import Object  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True),
        headless=True,
    )
    env.launch()
    rows = []
    try:
        task = env.get_task(task_class("plug_charger_in_power_supply"))
        task.set_variation(0)
        for episode_index in range(64):
            seed = 730000 + episode_index
            random.seed(seed)
            np.random.seed(seed)
            _, observation = task.reset()
            hole0 = np.asarray(Object.get_object("hole_visual0").get_position(), np.float32)
            hole1 = np.asarray(Object.get_object("hole_visual1").get_position(), np.float32)
            # RLBench Plug sequence: waypoint2 is pre-insertion, waypoint3 is
            # the final seated pose where the demonstrator opens the gripper.
            waypoint = np.asarray(Object.get_object("waypoint3").get_pose(), np.float32)
            row = args.out / f"episode{episode_index}.npz"
            np.savez_compressed(
                row,
                schema=np.asarray("eiwam.rlbench-plug-train-geometry.v2"),
                episode_index=np.asarray(episode_index, np.int64),
                seed=np.asarray(seed, np.int64),
                front_rgb=np.asarray(observation.front_rgb, np.uint8),
                front_point_cloud=np.asarray(observation.front_point_cloud, np.float32),
                front_extrinsics=np.asarray(observation.misc["front_camera_extrinsics"], np.float32),
                front_intrinsics=np.asarray(observation.misc["front_camera_intrinsics"], np.float32),
                socket_hole_center=(0.5 * (hole0 + hole1)).astype(np.float32),
                socket_hole_axis=(hole1 - hole0).astype(np.float32),
                final_insertion_waypoint_pose=waypoint,
                policy_privileged_state_used=np.asarray(False),
                training_supervision_only=np.asarray(True),
                official_validation_used=np.asarray(False),
                sealed_test_used=np.asarray(False),
            )
            rows.append({"episode_index": episode_index, "seed": seed, "file": row.name})
            print(f"[plug-train-geometry] episode={episode_index} seed={seed}", flush=True)
    finally:
        env.shutdown()
    summary = {
        "schema": "eiwam.rlbench-plug-train-geometry-collection.v2",
        "task": "plug_charger_in_power_supply",
        "optimization_episode_indices": [0, 63],
        "seed_range": [730000, 730063],
        "entries": len(rows),
        "training_supervision": ["socket_hole_center", "socket_hole_axis", "final_insertion_waypoint_pose"],
        "waypoint_semantics": {"waypoint2": "pre_insertion", "waypoint3": "final_insertion_release"},
        "inference_inputs": ["front_rgb", "front_point_cloud"],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
