#!/usr/bin/env python3
"""Development gate for selection-approved contact-aware route splicing."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-progress-route-splice",
        "--trajectory-route-open-fridge-progress-route-splice-max-shift",
        "0.50",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-fallback",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-threshold",
        "0.12",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-window",
        "4",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase943-open-fridge-contact-aware-splice-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase943_contact_aware_progress_splice_gate": {
        "selection_decision": (
            "results/phase942_rlbench_open_fridge_contact_aware_splice_selection/"
            "paired_summary.json"
        ),
        "maximum_train_episode_index": 63,
        "closed_loop_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "contact_loss_progress_margin": 0.12,
        "contact_loss_consecutive_observations": 4,
        "maximum_route_coordinate_alignment_m": 0.50,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
