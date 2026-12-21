#!/usr/bin/env python3
"""Strict calibration gate for bounded CloseMicrowave RGB-D contact alignment."""

from __future__ import annotations

import numpy as np

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "close_microwave"
RIDGE = (
    base.runner.ROOT
    / "results/phase716_rlbench_close_microwave_contact_ridge/close_microwave_contact_ridge.npz"
)
CANDIDATE_RUNTIME = (
    base.runner.ROOT / "scripts/run_eiwam_rlbench_phase716_candidate.py"
)
with np.load(RIDGE, allow_pickle=False) as artifact:
    MAX_SHIFT = float(np.asarray(artifact["max_runtime_shift_m"]).item())
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-close-microwave-contact-ridge", str(RIDGE),
        "--trajectory-route-close-microwave-contact-ridge-max-shift", str(MAX_SHIFT),
    ]
    command[2] = str(CANDIDATE_RUNTIME)
    return command


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase717-close-microwave-contact-ridge-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_contact_ridge": {
        "artifact": str(RIDGE),
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "maximum_xyz_shift_m": MAX_SHIFT,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
