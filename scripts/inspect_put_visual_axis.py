#!/usr/bin/env python3
"""Object-debug comparison of observation-only PutUmbrella axis estimates."""

from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.utils import name_to_task_class

from collect_phase125_rlbench_rgbd import make_observation_config
ROUTE = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/data/rlbench_mt15_rgbd_pilot/"
    "put_umbrella_in_umbrella_stand/variation0/episode3.npz"
)
SOURCE = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/src/sparseroute_wam/models/"
    "rlbench_trajectory_route.py"
)
SPEC = importlib.util.spec_from_file_location("rlbench_trajectory_route", SOURCE)
assert SPEC is not None and SPEC.loader is not None
ROUTE_MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ROUTE_MODULE
SPEC.loader.exec_module(ROUTE_MODULE)
pointcloud_from_depth_and_camera_params = (
    ROUTE_MODULE.pointcloud_from_depth_and_camera_params
)
umbrella_handle_axis_xy = ROUTE_MODULE.umbrella_handle_axis_xy
umbrella_handle_grasp_point = ROUTE_MODULE.umbrella_handle_grasp_point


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
        np.random.seed(730081)
        _, observation = task.reset()
        query_points = pointcloud_from_depth_and_camera_params(
            observation.front_depth,
            observation.misc["front_camera_extrinsics"],
            observation.misc["front_camera_intrinsics"],
        )
        query_grasp = umbrella_handle_grasp_point(
            observation.front_rgb, query_points
        )
        query_axis = umbrella_handle_axis_xy(
            observation.front_rgb, query_points, query_grasp
        )
        query_pose = np.asarray(Shape("umbrella").get_pose()).tolist()

        with np.load(ROUTE) as episode:
            route_points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            route_grasp = umbrella_handle_grasp_point(
                episode["front_rgb"][0], route_points
            )
            route_axis = umbrella_handle_axis_xy(
                episode["front_rgb"][0], route_points, route_grasp
            )
        yaw = None
        if query_axis is not None and route_axis is not None:
            yaw = float(np.arctan2(
                route_axis[0] * query_axis[1] - route_axis[1] * query_axis[0],
                route_axis @ query_axis,
            ))
        print(json.dumps({
            "object_debug_only": True,
            "seed": 730081,
            "route": str(ROUTE),
            "query_grasp": None if query_grasp is None else query_grasp.tolist(),
            "route_grasp": None if route_grasp is None else route_grasp.tolist(),
            "query_axis": None if query_axis is None else query_axis.tolist(),
            "route_axis": None if route_axis is None else route_axis.tolist(),
            "visual_yaw_delta_rad": yaw,
            "visual_yaw_delta_deg": None if yaw is None else float(np.degrees(yaw)),
            "query_umbrella_pose_diagnostic": query_pose,
        }, indent=2))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
