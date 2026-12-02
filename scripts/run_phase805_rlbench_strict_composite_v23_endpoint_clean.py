#!/usr/bin/env python3
"""Clean MT15 rerun of the accepted endpoint composite after Phase804 interruption."""

from __future__ import annotations

import run_phase804_rlbench_strict_composite_v23_endpoint as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase805-strict-composite-v23-endpoint-clean.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase805_clean_rerun": {
        "reason": "phase804 was interrupted during a resource-concurrency adjustment",
        "phase804_results_reused": False,
        "rollout_seeds": [730072, 730073, 730074, 730075,
                          730076, 730077, 730078, 730079],
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
