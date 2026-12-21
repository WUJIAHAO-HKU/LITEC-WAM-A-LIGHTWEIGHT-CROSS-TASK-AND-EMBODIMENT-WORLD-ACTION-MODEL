#!/usr/bin/env python3
"""Train-seed-only pilot: can RLBench's scripted expert recover after a real EE perturbation?"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--task", default="reach_target")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--perturb-m", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 <= args.episode_index <= 63:
        raise ValueError("pilot permits only training episode indices 0–63")
    if not 0 < args.perturb_m <= 0.03:
        raise ValueError("pilot perturbation must be in (0, 30mm]")
    seed = 730000 + args.episode_index
    random.seed(seed)
    np.random.seed(seed)
    sys.path.insert(0, str(args.rlbench_root / "rlbench_upstream"))
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from rlbench.utils import name_to_task_class

    config = ObservationConfig()
    config.set_all(False)
    config.front_camera.rgb = True
    config.wrist_camera.rgb = True
    config.front_camera.image_size = [64, 64]
    config.wrist_camera.image_size = [64, 64]
    config.gripper_pose = True
    config.gripper_open = True
    config.joint_positions = True
    env = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=config, headless=True,
    )
    env.launch()
    try:
        task = env.get_task(name_to_task_class(args.task))
        task.set_variation(0)
        _, start = task.reset()
        start_pose = np.asarray(start.gripper_pose, dtype=np.float32)
        action = np.concatenate((start_pose.copy(), [float(start.gripper_open >= 0.5)])).astype(np.float32)
        action[0] += args.perturb_m
        shifted, _, _ = task.step(action)
        shifted_pose = np.asarray(shifted.gripper_pose, dtype=np.float32)
        demo = task._scene.get_demo(record=True, randomly_place=False)
        final_success, _ = task._task.success()
        first_demo_pose = np.asarray(demo[0].gripper_pose, dtype=np.float32)
        print(json.dumps({
            "task": args.task, "episode_index": args.episode_index, "seed": seed,
            "start_xyz": start_pose[:3].tolist(),
            "shifted_xyz": shifted_pose[:3].tolist(),
            "actual_perturb_m": float(np.linalg.norm(shifted_pose[:3] - start_pose[:3])),
            "first_demo_matches_shifted_m": float(np.linalg.norm(first_demo_pose[:3] - shifted_pose[:3])),
            "recovery_demo_frames": len(demo),
            "expert_final_success": bool(final_success),
        }))
    finally:
        env.shutdown()


if __name__ == "__main__":
    main()
