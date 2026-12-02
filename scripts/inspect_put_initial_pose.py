#!/usr/bin/env python3
"""Object-debug only: compare PutUmbrella initial geometry across fixed seeds."""

from __future__ import annotations

import json

import numpy as np
from pyrep.objects.proximity_sensor import ProximitySensor
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.utils import name_to_task_class

from collect_phase125_rlbench_rgbd import make_observation_config


def main() -> None:
    environment = Environment(
        MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=make_observation_config(64),
        headless=True,
    )
    environment.launch()
    try:
        task = environment.get_task(
            name_to_task_class("put_umbrella_in_umbrella_stand")
        )
        task.set_variation(0)
        rows = []
        for seed in list(range(730000, 730010)) + list(range(730080, 730090)):
            np.random.seed(seed)
            task.reset()
            umbrella = Shape("umbrella")
            sensor = ProximitySensor("success")
            rows.append({
                "seed": seed,
                "split": "train" if seed < 730080 else "train_heldout",
                "umbrella_pose": np.asarray(umbrella.get_pose()).tolist(),
                "sensor_pose": np.asarray(sensor.get_pose()).tolist(),
            })
        print(json.dumps({"object_debug_only": True, "rows": rows}, indent=2))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
