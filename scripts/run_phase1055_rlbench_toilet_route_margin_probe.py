#!/usr/bin/env python3
"""Route-isolated terminal-margin probe for the two stable Toilet failures."""

from __future__ import annotations

import os

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


TASK = os.environ["PHASE1055_TASK"]
SEED = int(os.environ["PHASE1055_SEED"])
ROUTE = int(os.environ["PHASE1055_ROUTE"])
EXTENSION = float(os.environ["PHASE1055_EXTENSION"])
allowed = {
    ("toilet_seat_down", 730079, 49),
    ("toilet_seat_up", 730079, 8),
}
if (TASK, SEED, ROUTE) not in allowed or EXTENSION not in {0.010, 0.020, 0.040}:
    raise ValueError("unsupported Phase1055 probe")

runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (SEED,)
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-terminal-extension",
        f"{EXTENSION:.3f}",
        "--trajectory-route-terminal-extension-tasks",
        TASK,
        "--trajectory-route-terminal-extension-route-indices",
        str(ROUTE),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1055-toilet-route-margin-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1055_toilet_route_margin": {
        "task": TASK,
        "development_seed": SEED,
        "target_train_route_index": ROUTE,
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
