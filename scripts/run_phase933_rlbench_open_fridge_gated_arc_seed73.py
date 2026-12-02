#!/usr/bin/env python3
"""Screen retrieval-gated RGB-D alignment and learned hinge-arc extension."""

from __future__ import annotations

import run_phase920a_rlbench_open_fridge_isolated8 as base


runner = base.runner
runner.SEEDS = (730073,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-alignment",
        "--trajectory-route-open-fridge-front-coarse-alignment",
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance", "0.06",
        "--trajectory-route-open-fridge-arc-extension", "0.03",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase933-open-fridge-gated-arc-seed73.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase933_open_fridge_retrieval_gated_arc": {
        "task": "open_fridge",
        "seed": 730073,
        "baseline_success": False,
        "minimum_retrieval_distance": 0.06,
        "hinge_arc_extension_m": 0.03,
        "arc_source": "selected_train_trajectory_circle_fit",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
