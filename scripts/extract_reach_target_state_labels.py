#!/usr/bin/env python3
"""Extract train/validation-only RLBench reach_target world-state labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def observation_config():
    from rlbench.observation_config import ObservationConfig

    config = ObservationConfig()
    config.set_all(False)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-base", type=int, default=730000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--train-episodes", type=int, default=90)
    args = parser.parse_args()
    if not 0 < args.train_episodes <= args.episodes:
        raise ValueError("train episode count must be within the extracted range")

    upstream = args.rlbench_root.resolve() / "rlbench_upstream"
    sys.path.insert(0, str(upstream))
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.tasks.reach_target import ReachTarget

    action_mode = MoveArmThenGripper(
        EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()
    )
    environment = Environment(
        action_mode, obs_config=observation_config(), headless=True
    )
    environment.launch()
    task = environment.get_task(ReachTarget)
    rows = []
    try:
        task.set_variation(0)
        for episode_index in range(args.episodes):
            seed = args.seed_base + episode_index
            np.random.seed(seed)
            task.reset()
            state = np.asarray(
                task._task.get_low_dim_state(), dtype=np.float32
            ).reshape(-1)
            if state.size != 3 or not np.isfinite(state).all():
                raise RuntimeError(f"invalid target state for seed {seed}: {state}")
            rows.append({
                "episode_index": episode_index,
                "seed": seed,
                "split": "train" if episode_index < args.train_episodes else "val",
                "target_xyz": state.astype(float).tolist(),
            })
            print(json.dumps(rows[-1]), flush=True)
    finally:
        environment.shutdown()
    payload = {
        "schema": "sparseroute-wam.rlbench-reach-state-labels.v1",
        "source": "RLBench ReachTarget.get_low_dim_state on fixed non-test seeds",
        "task": "reach_target",
        "variation": 0,
        "seed_base": args.seed_base,
        "episodes": args.episodes,
        "train_episodes": args.train_episodes,
        "test_data_used": False,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
