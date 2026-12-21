#!/usr/bin/env python3
"""Untuned fixed-state ToiletSeatUp gate baseline on episodes 72--79."""

from __future__ import annotations

import run_phase1138_rlbench_toilet_up_fixed_selection as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1145-toilet-up-fixed-gate-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1145_fixed_gate_baseline": {
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_steps": 400,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
