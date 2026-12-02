#!/usr/bin/env python3
"""Screen task-local RGB-D grasp-yaw alignment on two failed Put seeds."""

from __future__ import annotations

import run_phase1091_rlbench_put_endpoint_bound_failed_pair as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-grasp-yaw-alignment",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1092-put-grasp-yaw-failed-pair.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1092_task_local_grasp_yaw_screen": {
        "task": "put_umbrella_in_umbrella_stand",
        "screen_seeds": [730073, 730078],
        "parent_successes": 0,
        "rgbd_signal": "initial_umbrella_body_axis",
        "scope": "pregrasp_orientation_only",
        "endpoint_maximum_correction_m": 0.08,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
