#!/usr/bin/env python3
"""Strict 76--79 heldout gate for a Phase757-passing recovery head."""

from __future__ import annotations

import json
import os

import run_phase714_rlbench_strict_composite_v22 as base


SHORT = os.environ["PHASE758_TASK"]
DECISION = base.runner.ROOT / "results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json"
record = json.loads(DECISION.read_text())["decisions"][SHORT]
if not record["accepted"] or record["selected"] is None:
    raise RuntimeError(f"Phase757 candidate did not pass calibration for {SHORT}")
selected = record["selected"]
TASK = record["task"]
HORIZON = int(selected["horizon"])
WEIGHT = float(selected["residual_weight"])
CHECKPOINT = selected["checkpoint"]
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase745_candidate.py")
    return command + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", "12", "--keypose-route-threshold", "0.003",
        "--keypose-route-min-step", "20", "--keypose-route-horizon", str(HORIZON),
        "--keypose-route-cooldown", "8", "--keypose-route-max-triggers", "8",
        "--keypose-route-action-scale", "1.0",
        "--hybrid-point-route-residual-tasks", TASK,
        "--hybrid-point-route-residual-weight", str(WEIGHT),
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730076, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase758-{SHORT}-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase758_stagnation_recovery_heldout": {
        "task": TASK, "checkpoint": str(CHECKPOINT), "horizon": HORIZON,
        "residual_weight": WEIGHT, "trigger_window": 12,
        "trigger_threshold_m": 0.003, "minimum_step": 20,
        "cooldown": 8, "maximum_triggers": 8,
        "heldout_development_episode_indices": [76, 79],
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__": runner.main()
