#!/usr/bin/env python3
"""Strict PutUmbrella object-target scene-route closed-loop gate."""

from __future__ import annotations

import run_phase577_rlbench_put_observation_closed_loop_gate as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command.remove("--trajectory-route-put-online-tip-servo")
    command += [
        "--trajectory-route-put-scene-route-alignment",
        "--trajectory-route-put-scene-route-centre-weight", "0.25",
        "--trajectory-route-put-scene-route-axis-weight", "1.0",
        "--trajectory-route-put-scene-route-target-weight", "8.0",
        "--trajectory-route-put-grasp-yaw-alignment",
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase580-put-scene-route-{base.SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "put_object_target_scene_route": True,
    "scene_route_weights": {"centre": 0.25, "axis": 1.0, "target": 8.0},
    "weights_selected_on_offline_episode_indices": [64, 71],
    "rigid_grasp_yaw_alignment": True,
    "online_pixel_jacobian_probe": False,
}


if __name__ == "__main__":
    runner.main()
