#!/usr/bin/env python3
"""Task-wise strict development gate for the Phase574 composed metric."""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as phase546


runner = phase546.runner
CHECKPOINT = (
    runner.ROOT
    / "results/phase574_rlbench_strict64_composed_costaware_metric/metric_composed.pt"
)
IMPROVED_TASKS = (
    "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand",
    "slide_cabinet_open",
    "close_fridge",
    "pick_and_lift",
    "open_box",
    "open_microwave",
    "unplug_charger",
    "open_fridge",
)
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}

variant = os.environ.get("PHASE575_VARIANT", "").strip().lower()
split = os.environ.get("PHASE575_SPLIT", "").strip().lower()
requested = tuple(filter(None, os.environ.get("PHASE575_TASKS", "").split(",")))
tasks = requested or IMPROVED_TASKS
if variant not in {"baseline", "composed"}:
    raise ValueError("PHASE575_VARIANT must be baseline or composed")
if split not in SPLITS:
    raise ValueError("PHASE575_SPLIT must be calibration or heldout")
if not tasks or not set(tasks) <= set(IMPROVED_TASKS):
    raise ValueError("PHASE575_TASKS must be a nonempty subset of improved tasks")
if len(tasks) != len(set(tasks)):
    raise ValueError("PHASE575_TASKS cannot contain duplicates")
if variant == "composed" and not CHECKPOINT.is_file():
    raise FileNotFoundError(CHECKPOINT)

runner.TASKS = tasks
runner.SEEDS = SPLITS[split]
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase575-576-composed-taskwise-"
    f"{split}-{variant}.v1"
)
parent_policy_command = phase546.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if variant == "composed":
        command += ["--trajectory-route-metric-checkpoint", str(CHECKPOINT)]
    return command


runner.policy_command = policy_command
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase574_composed_metric_enabled": variant == "composed",
    "phase574_checkpoint": str(CHECKPOINT) if variant == "composed" else None,
    "phase574_parameter_count": 474112,
    "development_split": split,
    "development_tasks": list(tasks),
    "preregistered_acceptance": {
        "unit": "task",
        "successes": "composed_strictly_greater_than_baseline",
        "tie_policy": "disable_that_task_adapter",
        "heldout_allowed_only_for_calibration_winners": True,
    },
}
parent_summarize = runner.summarize


def summarize(adapter, out):
    summary = parent_summarize(adapter, out)
    summary["protocol"]["closed_loop_gate_episode_indices"] = (
        [72, 75] if split == "calibration" else [76, 79]
    )
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, out / "summary.json")
    return summary


runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
