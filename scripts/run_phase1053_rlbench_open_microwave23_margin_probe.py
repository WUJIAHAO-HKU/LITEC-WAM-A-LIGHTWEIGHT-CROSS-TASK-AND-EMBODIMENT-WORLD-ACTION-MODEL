#!/usr/bin/env python3
"""Train-route-23-only OpenMicrowave terminal-margin probe."""

from __future__ import annotations

import os

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = "open_microwave"
EXTENSION = float(os.environ["PHASE1053_EXTENSION"])
if EXTENSION not in {0.005, 0.010, 0.020, 0.040, 0.080, 0.120}:
    raise ValueError(f"unsupported Phase1053 extension: {EXTENSION}")

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730073,)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-terminal-extension",
        f"{EXTENSION:.3f}",
        "--trajectory-route-terminal-extension-tasks",
        TASK,
        "--trajectory-route-terminal-extension-route-indices",
        "23",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1053-open-microwave23-margin-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1053_open_microwave23_margin": {
        "task": TASK,
        "development_seed": 730073,
        "target_train_route_index": 23,
        "terminal_extension_m": EXTENSION,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
