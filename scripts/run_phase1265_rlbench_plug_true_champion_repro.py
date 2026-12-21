#!/usr/bin/env python3
"""Low-contention repro of the accepted phase913 Plug gate successes."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = (730072, 730077)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1265-plug-true-champion-repro.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1265_true_champion_repro": {
        "episode_indices": [72, 77],
        "parent_candidate": "phase913 exact default Plug route configuration",
        "plug_route_rank": -1,
        "parallel_rollouts": 1,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
