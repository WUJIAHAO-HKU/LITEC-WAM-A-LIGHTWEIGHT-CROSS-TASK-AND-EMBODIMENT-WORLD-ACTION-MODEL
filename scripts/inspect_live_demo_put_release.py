#!/usr/bin/env python3
"""Inspect successful PutUmbrella release geometry on a training seed."""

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


SEED = 730003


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
        np.random.seed(730000)
        task.reset()
        np.random.seed(SEED)
        umbrella = Shape("umbrella")
        sensor = ProximitySensor("success")
        tip = task._robot.arm.get_tip()
        previous_gripper = None
        index = 0
        records = []

        def callback(observation) -> None:
            nonlocal previous_gripper, index
            index += 1
            gripper = float(observation.gripper_open)
            detected = bool(sensor.is_detected(umbrella))
            changed = previous_gripper is None or gripper != previous_gripper
            if changed or detected:
                records.append({
                    "index": index,
                    "gripper": gripper,
                    "grasped": [
                        value.get_name()
                        for value in task._robot.gripper.get_grasped_objects()
                    ],
                    "detected": detected,
                    "ee_pose": np.asarray(observation.gripper_pose).tolist(),
                    "umbrella_pose": np.asarray(umbrella.get_pose()).tolist(),
                    "umbrella_relative_tip": np.asarray(
                        umbrella.get_pose(relative_to=tip)
                    ).tolist(),
                    "umbrella_relative_sensor": np.asarray(
                        umbrella.get_pose(relative_to=sensor)
                    ).tolist(),
                    "sensor_pose": np.asarray(sensor.get_pose()).tolist(),
                })
            previous_gripper = gripper

        demo, = task.get_demos(
            amount=1,
            live_demos=True,
            callable_each_step=callback,
            max_attempts=3,
        )
        print(json.dumps({
            "seed": SEED,
            "demo_length": len(demo),
            "records": records,
        }, indent=2))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
