#!/usr/bin/env python3
"""Calibration gate for route-relative Plug carry endpoint compensation."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "plug_charger_in_power_supply"
ARTIFACT = (
    base.runner.ROOT / "results/phase722_rlbench_plug_carry_offset/plug_carry_offset.npz"
)
CANDIDATE_RUNTIME = base.runner.ROOT / "scripts/run_eiwam_rlbench_phase722_candidate.py"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-carry-offset", str(ARTIFACT),
    ]
    command[2] = str(CANDIDATE_RUNTIME)
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase723-plug-carry-offset-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_carry_endpoint_compensation": {
        "artifact": str(ARTIFACT),
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
