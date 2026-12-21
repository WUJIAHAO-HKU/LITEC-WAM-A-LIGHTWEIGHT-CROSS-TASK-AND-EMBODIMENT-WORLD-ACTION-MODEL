#!/usr/bin/env python3
"""Sequential infrastructure retry for the timed-out Put selection seed 730065."""

from __future__ import annotations

import run_phase1274_rlbench_put_champion_selection_baseline as base


runner = base.runner
runner.SEEDS = (730065,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1274b-put-seed65-infra-retry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1274b_infrastructure_retry": {
        "seed": 730065,
        "reason": "phase1274 EnvironmentStepTimeoutError",
        "parallelism": 1,
        "policy_unchanged": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
