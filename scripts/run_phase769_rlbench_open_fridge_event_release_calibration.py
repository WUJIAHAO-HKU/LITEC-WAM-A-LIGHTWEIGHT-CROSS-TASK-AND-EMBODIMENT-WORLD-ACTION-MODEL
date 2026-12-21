#!/usr/bin/env python3
"""Calibration gate for observation/actuation gripper-event deadlock release."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
AFTER = int(os.environ.get("PHASE769_AFTER", "8"))
if AFTER not in {4, 8}:
    raise ValueError("PHASE769_AFTER must be 4 or 8")
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    deployed = str(runner.ROOT / "scripts/run_eiwam_rlbench.py")
    candidate = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase769_candidate.py")
    command[command.index(deployed)] = candidate
    return command + [
        "--trajectory-route-observation-progress-event-release-tasks", TASK,
        "--trajectory-route-observation-progress-event-release-after", str(AFTER),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase769-open-fridge-event-release-{AFTER}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase769_observation_actuation_event_release": {
        "task": TASK,
        "stagnant_cursor_observations": AFTER,
        "trigger": "pending demonstrated gripper transition",
        "uses_live_observation_only": True,
        "uses_simulator_privileged_state": False,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
