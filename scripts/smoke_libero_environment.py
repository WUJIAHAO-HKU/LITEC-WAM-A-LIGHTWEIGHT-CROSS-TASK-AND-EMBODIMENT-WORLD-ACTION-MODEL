#!/usr/bin/env python3
"""Create one official LIBERO task, replay state zero, and take five no-op steps."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402


def main() -> None:
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    if not bddl.is_file():
        raise FileNotFoundError(bddl)
    states = suite.get_task_init_states(0)
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_heights=64, camera_widths=64
    )
    try:
        env.reset()
        observation = env.set_init_state(states[0])
        reward = 0.0
        done = False
        for _ in range(5):
            observation, reward, done, _ = env.step(np.zeros(7, dtype=np.float32))
        required = {"agentview_image", "robot0_eye_in_hand_image", "robot0_joint_pos"}
        missing = sorted(required.difference(observation))
        if missing:
            raise RuntimeError(f"missing observations: {missing}")
        payload = {
            "passed": True,
            "suite": "libero_spatial",
            "task_id": 0,
            "instruction": task.language,
            "initial_states": int(states.shape[0]),
            "agentview_shape": list(observation["agentview_image"].shape),
            "wrist_shape": list(observation["robot0_eye_in_hand_image"].shape),
            "joint_shape": list(observation["robot0_joint_pos"].shape),
            "reward_after_noops": float(reward),
            "done_after_noops": bool(done),
        }
        print(json.dumps(payload, sort_keys=True))
    finally:
        env.close()


if __name__ == "__main__":
    main()
