#!/usr/bin/env python3
"""Heldout 76--79 gate for the selected OpenFridge de-anchor variant."""

from __future__ import annotations

import json

import run_phase714_rlbench_strict_composite_v22 as base


DECISION = base.runner.ROOT / "results/phase761_rlbench_open_fridge_deanchor_calibration/decision.json"
record = json.loads(DECISION.read_text())
if not record["accepted"] or record["selected"] is None:
    raise RuntimeError("Phase761 OpenFridge candidate did not pass calibration")
VARIANT = record["selected"]["variant"]
CONFIGS = {
    "exact": {"candidates": 3, "window": 28, "min_step": 75, "threshold": 0.98},
    "fast": {"candidates": 5, "window": 12, "min_step": 50, "threshold": 1.0},
}
config = CONFIGS[VARIANT]
TASK = "open_fridge"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", str(config["candidates"]),
        "--trajectory-route-observation-progress-anchor-tasks", "slide_cabinet_open", "close_fridge",
        "--trajectory-route-observation-progress-cursor-stall-window", str(config["window"]),
        "--trajectory-route-observation-progress-task-stall-min-step", f"{TASK}={config['min_step']}",
        "--trajectory-route-observation-progress-task-incomplete-threshold", f"{TASK}={config['threshold']}",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730076, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase762-open-fridge-deanchor-{VARIANT}-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase762_open_fridge_deanchored_recovery_heldout": {
        "variant": VARIANT, **config,
        "observation_progress_anchor_enabled_for_open_fridge": False,
        "heldout_development_episode_indices": [76, 79],
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__": runner.main()
