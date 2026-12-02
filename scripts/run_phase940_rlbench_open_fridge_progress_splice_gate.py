#!/usr/bin/env python3
"""Development gate for selection-approved OpenFridge progress-route splice."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-progress-route-splice",
        "--trajectory-route-open-fridge-progress-route-splice-max-shift",
        "0.40",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase940-open-fridge-progress-splice-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase940_progress_preserving_route_splice_gate": {
        "selection_decision": (
            "results/phase939_rlbench_open_fridge_progress_splice_selection/"
            "paired_summary.json"
        ),
        "maximum_train_episode_index": 63,
        "closed_loop_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_rigid_splice_alignment_m": 0.40,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
