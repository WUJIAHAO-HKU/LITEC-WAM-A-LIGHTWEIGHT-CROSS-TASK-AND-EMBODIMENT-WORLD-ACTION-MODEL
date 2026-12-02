#!/usr/bin/env python3
"""Fast fixed-state screen of conservative ToiletSeatUp grasp corrections."""

from __future__ import annotations

import os

import run_phase1138_rlbench_toilet_up_fixed_selection as base


CAP = float(os.environ["PHASE1140_CAP"])
if CAP not in {0.020, 0.030, 0.040}:
    raise ValueError("unsupported Phase1140 correction cap")

runner = base.runner
runner.SEEDS = (730064, 730065, 730066, 730069)
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-toilet-grasp-ridge-max-shift", f"{CAP:.3f}",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 120"
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1140-toilet-up-grasp-cap-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1140_conservative_grasp_cap_screen": {
        "maximum_xy_shift_m": CAP,
        "fixed_selection_failure_seeds": [730064, 730065, 730066, 730069],
        "screen_max_steps": 120,
        "not_an_acceptance_gate": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
