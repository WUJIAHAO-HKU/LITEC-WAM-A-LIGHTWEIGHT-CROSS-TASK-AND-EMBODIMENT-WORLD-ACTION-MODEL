#!/usr/bin/env python3
"""Direct-magnitude OpenFridge world-action selection screen."""

from __future__ import annotations

import run_phase1127_rlbench_open_fridge_action_screen as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1128-open-fridge-direct-action-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1128_open_fridge_direct_action": {
        "screen_seed": 730064,
        "bounded_direct_action_weight": 0.35,
        "maximum_action_pulses": 16,
        "reason": "escape_near_zero_route_equilibrium",
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
