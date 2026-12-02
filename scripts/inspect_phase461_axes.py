#!/usr/bin/env python3
"""Observation-only coverage check for Phase461 umbrella axes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.utils import name_to_task_class

from collect_phase125_rlbench_rgbd import make_observation_config


PAPER = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = PAPER / "src/sparseroute_wam/models/rlbench_trajectory_route.py"
DATA = PAPER / "data/rlbench_mt15_rgbd_pilot/put_umbrella_in_umbrella_stand/variation0"
EPISODES = {
    730080: 50, 730081: 3, 730082: 65, 730083: 28, 730084: 75,
    730085: 25, 730086: 78, 730087: 21, 730088: 23, 730089: 55,
}
IMAGE_DIR = PAPER / "results/phase464_put_axis_images"
SPEC = importlib.util.spec_from_file_location("rlbench_trajectory_route", SOURCE)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def axis(rgb, points, reference=None):
    value = MODULE.umbrella_body_axis_xy(rgb, points, reference)
    if value is None:
        value = MODULE.umbrella_handle_axis_xy(rgb, points, reference)
    return None if value is None else value.tolist()


def grasp(rgb, points):
    value = MODULE.umbrella_handle_grasp_point(rgb, points)
    return None if value is None else value.tolist()


def main() -> None:
    environment = Environment(
        MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=make_observation_config(64), headless=True,
    )
    environment.launch()
    try:
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        task = environment.get_task(name_to_task_class("put_umbrella_in_umbrella_stand"))
        task.set_variation(0)
        rows = []
        for seed, episode_index in EPISODES.items():
            np.random.seed(seed)
            _, observation = task.reset()
            query_points = MODULE.pointcloud_from_depth_and_camera_params(
                observation.front_depth,
                observation.misc["front_camera_extrinsics"],
                observation.misc["front_camera_intrinsics"],
            )
            Image.fromarray(np.asarray(observation.front_rgb, np.uint8)).save(
                IMAGE_DIR / f"seed{seed}_query.png"
            )
            query_grasp = MODULE.umbrella_handle_grasp_point(
                observation.front_rgb, query_points
            )
            query_axis = MODULE.umbrella_body_axis_xy(
                observation.front_rgb, query_points, query_grasp
            )
            if query_axis is None:
                query_axis = MODULE.umbrella_handle_axis_xy(
                    observation.front_rgb, query_points, query_grasp
                )
            path = DATA / f"episode{episode_index}.npz"
            with np.load(path) as episode:
                Image.fromarray(np.asarray(episode["front_rgb"][0], np.uint8)).save(
                    IMAGE_DIR / f"seed{seed}_episode{episode_index}_route.png"
                )
                route_points = MODULE.pointcloud_from_depth_and_camera_params(
                    episode["front_depth"][0], episode["front_extrinsics"][0],
                    episode["front_intrinsics"][0],
                )
                route_grasp = MODULE.umbrella_handle_grasp_point(
                    episode["front_rgb"][0], route_points
                )
                route_axis = MODULE.umbrella_body_axis_xy(
                    episode["front_rgb"][0], route_points, route_grasp
                )
                if route_axis is None:
                    route_axis = MODULE.umbrella_handle_axis_xy(
                        episode["front_rgb"][0], route_points, route_grasp
                    )
            yaw = None
            if query_axis is not None and route_axis is not None:
                yaw = float(np.arctan2(
                    route_axis[0] * query_axis[1] - route_axis[1] * query_axis[0],
                    route_axis @ query_axis,
                ))
                yaw = float((yaw + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
            rows.append({
                "seed": seed, "episode": episode_index,
                "query_grasp": None if query_grasp is None else query_grasp.tolist(),
                "query_axis": None if query_axis is None else query_axis.tolist(),
                "route_grasp": None if route_grasp is None else route_grasp.tolist(),
                "route_axis": None if route_axis is None else route_axis.tolist(),
                "yaw_rad": yaw,
            })
        print(json.dumps(rows, indent=2))
    finally:
        environment.shutdown()


if __name__ == "__main__":
    main()
