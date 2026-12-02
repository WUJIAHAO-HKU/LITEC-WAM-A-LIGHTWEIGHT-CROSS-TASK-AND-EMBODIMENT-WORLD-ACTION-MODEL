#!/usr/bin/env python3
"""Screen a train-trajectory hinge-arc extension without RGB-D route changes."""

from __future__ import annotations

import run_phase920a_rlbench_open_fridge_isolated8 as base


runner = base.runner
runner.SEEDS = (730073,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-arc-extension", "0.05",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase934-open-fridge-route-arc-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase934_open_fridge_train_route_arc": {
        "task": "open_fridge",
        "seed": 730073,
        "baseline_success": False,
        "hinge_arc_extension_m": 0.05,
        "arc_source": "selected_train_trajectory_circle_fit",
        "rgbd_alignment_required": False,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
