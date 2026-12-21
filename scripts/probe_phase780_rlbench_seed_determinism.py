#!/usr/bin/env python3
"""Probe whether a nominal RLBench seed reproduces the same reset state."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np


ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
sys.path.insert(0, str(ROOT / "controlvla_eval"))
sys.path.insert(0, str(ROOT / "rlbench_upstream"))

from run_rlbench_eval import make_observation_config, task_class  # noqa: E402
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa: E402
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa: E402
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa: E402
from rlbench.environment import Environment  # noqa: E402


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    environment = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True), headless=True,
    )
    environment.launch()
    try:
        task_env = environment.get_task(task_class("open_fridge"))
        random.seed(args.seed)
        np.random.seed(args.seed)
        task_env.set_variation(0)
        descriptions, observation = task_env.reset()
        root = task_env._task.boundary_root()
        payload = {
            "seed": args.seed,
            "description": descriptions[0],
            "root_position": list(map(float, root.get_position())),
            "root_orientation": list(map(float, root.get_orientation())),
            "front_rgb_sha256": digest(np.asarray(observation.front_rgb, np.uint8)),
            "front_points_sha256": digest(np.asarray(observation.front_point_cloud, np.float32)),
            "gripper_pose": np.asarray(observation.gripper_pose, np.float32).tolist(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
