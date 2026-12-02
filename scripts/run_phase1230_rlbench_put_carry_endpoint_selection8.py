#!/usr/bin/env python3
"""Full eight-seed selection screen for the sparse Put carry endpoint expert."""

from __future__ import annotations

from pathlib import Path

import run_phase1229_rlbench_put_carry_endpoint_screen as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = base.policy_command
runner.OUT = ROOT / "results/phase1230_rlbench_put_carry_endpoint_selection8"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1230-put-carry-endpoint-selection8.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1230_put_carry_endpoint_selection": {
        "selection_episode_indices": [64, 71],
        "paired_baseline_successes": 0,
        "paired_baseline_trials": 8,
        "candidate_acceptance_rule": "strictly more successes with no material error regression",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
