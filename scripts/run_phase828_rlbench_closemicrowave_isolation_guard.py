#!/usr/bin/env python3
"""Two-seed fail-fast guard for task isolation before the MT15 rerun."""

from __future__ import annotations

import run_phase829_rlbench_strict_composite_v26_taskisolated as base


runner = base.runner
runner.TASKS = ("close_microwave",)
runner.SEEDS = (730072, 730073)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase828-closemicrowave-isolation-guard.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase828_task_isolation_guard": {
        "task": "close_microwave",
        "seeds": [730072, 730073],
        "expected_champion_successes": 2,
        "initial_fingerprints_must_match_phase815": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
