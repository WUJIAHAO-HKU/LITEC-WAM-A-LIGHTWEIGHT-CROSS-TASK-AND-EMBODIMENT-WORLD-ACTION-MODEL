#!/usr/bin/env python3
"""Independent Put gate for the accepted body-missing confidence fallback."""

from __future__ import annotations

import run_phase1277_rlbench_put_body_missing_fallback_selection as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1279-put-body-missing-fallback-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1279_put_body_missing_confidence_fallback_gate": {
        "closed_loop_gate_episode_indices": [72, 79],
        "selection_screen_success_seed": 730064,
        "selection_screen_success_steps": 41,
        "baseline_gate_successes": 3,
        "baseline_gate_trials": 8,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
