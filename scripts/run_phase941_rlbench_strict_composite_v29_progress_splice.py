#!/usr/bin/env python3
"""Full MT15 regression of the accepted OpenFridge progress-route splice."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-progress-route-splice",
        "--trajectory-route-open-fridge-progress-route-splice-max-shift",
        "0.40",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase941-strict-composite-v29-progress-splice.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_open_fridge_progress_route_splice_v29": {
        "selection_decision": (
            "results/phase939_rlbench_open_fridge_progress_splice_selection/"
            "paired_summary.json"
        ),
        "development_gate_decision": (
            "results/phase940_rlbench_open_fridge_progress_splice_gate/"
            "paired_summary.json"
        ),
        "task_allowlist": ["open_fridge"],
        "maximum_rigid_splice_alignment_m": 0.40,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
