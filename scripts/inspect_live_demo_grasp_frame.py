#!/usr/bin/env python3
"""Inspect grasp-frame transforms in a train-seed RLBench live demo."""
import numpy as np

from pyrep.objects.proximity_sensor import ProximitySensor
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.utils import name_to_task_class

from collect_phase125_rlbench_rgbd import make_observation_config


SEED = 730072
environment = Environment(
    MoveArmThenGripper(JointVelocity(), Discrete()),
    obs_config=make_observation_config(64),
    headless=True,
)
environment.launch()
try:
    task = environment.get_task(name_to_task_class("plug_charger_in_power_supply"))
    task.set_variation(0)
    np.random.seed(730000)
    task.reset()
    np.random.seed(SEED)
    detector1, detector2 = Shape("detector1"), Shape("detector2")
    sensor1, sensor2 = ProximitySensor("sensor1"), ProximitySensor("sensor2")
    charger = Shape("charger")
    tip = task._robot.arm.get_tip()
    previous_gripper = None
    index = 0

    def callback(observation):
        global previous_gripper, index
        index += 1
        gripper = float(observation.gripper_open)
        hit1 = bool(sensor1.is_detected(detector1))
        hit2 = bool(sensor2.is_detected(detector2))
        changed = previous_gripper is None or gripper != previous_gripper
        if changed or (hit1 and hit2) or index % 50 == 0:
            print(
                "[live-demo-frame]",
                "index", index,
                "gripper", gripper,
                "grasped", [value.get_name() for value in task._robot.gripper.get_grasped_objects()],
                "hit", hit1, hit2,
                "ee", np.asarray(observation.gripper_pose).tolist(),
                "charger_rel_tip", charger.get_pose(relative_to=tip),
                "detector1_rel_tip", detector1.get_position(relative_to=tip),
                "detector2_rel_tip", detector2.get_position(relative_to=tip),
                "d1", (np.asarray(sensor1.get_position()) - np.asarray(detector1.get_position())).tolist(),
                "d2", (np.asarray(sensor2.get_position()) - np.asarray(detector2.get_position())).tolist(),
                flush=True,
            )
        previous_gripper = gripper

    demo, = task.get_demos(
        amount=1,
        live_demos=True,
        callable_each_step=callback,
        max_attempts=1,
    )
    print("[live-demo-complete]", len(demo), flush=True)
finally:
    environment.shutdown()
