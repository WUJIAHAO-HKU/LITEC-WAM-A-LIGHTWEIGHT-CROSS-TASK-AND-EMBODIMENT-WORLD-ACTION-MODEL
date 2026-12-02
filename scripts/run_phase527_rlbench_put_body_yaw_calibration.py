#!/usr/bin/env python3
"""Calibrate PutUmbrella body retrieval plus visual grasp-yaw alignment.

Only development-calibration seeds 72--75 are used.  The shared EI-WAM body
and RLBench adapter remain frozen; this wrapper activates observation-driven,
task-sparse routing at inference without touching official validation/test.
"""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "put_umbrella_in_umbrella_stand"
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", TASK,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-grasp-yaw-alignment",
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase527-put-body-yaw-calibration.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_tasks": [TASK],
    "geometry_calibration_seeds": list(range(730072, 730076)),
    "heldout_development_gate_seeds": list(range(730076, 730080)),
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "umbrella_grasp_alignment": True,
    "put_body_route_alignment": True,
    "put_grasp_yaw_alignment": True,
    "put_release_guard": True,
    "put_release_height_calibration": True,
    "put_release_matched_geometry": True,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
