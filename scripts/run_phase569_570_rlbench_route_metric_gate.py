#!/usr/bin/env python3
"""Strict two-stage online gate for the Phase568 sparse route metric.

The learned metric is fitted only on optimization episodes 0--63 and selected
only on offline-selection episodes 64--71.  This gate uses development seeds
72--75 for calibration and, only after a pass, 76--79 for confirmation.
Official validation episodes 80--89 and the sealed test remain untouched.
"""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as phase546


runner = phase546.runner
METRIC_CHECKPOINT = (
    runner.ROOT
    / "results/phase568_rlbench_strict64_route_metric/metric.pt"
)
WEAK_TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_fridge",
)
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}

variant = os.environ.get("PHASE569_VARIANT", "").strip().lower()
split = os.environ.get("PHASE569_SPLIT", "").strip().lower()
if variant not in {"baseline", "metric"}:
    raise ValueError("PHASE569_VARIANT must be baseline or metric")
if split not in SPLITS:
    raise ValueError("PHASE569_SPLIT must be calibration or heldout")
if variant == "metric" and not METRIC_CHECKPOINT.is_file():
    raise FileNotFoundError(METRIC_CHECKPOINT)

runner.TASKS = WEAK_TASKS
runner.SEEDS = SPLITS[split]
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase569-570-route-metric-"
    f"{split}-{variant}.v1"
)

parent_policy_command = phase546.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if variant == "metric":
        command += [
            "--trajectory-route-metric-checkpoint", str(METRIC_CHECKPOINT),
        ]
    return command


runner.policy_command = policy_command
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase568_route_metric_enabled": variant == "metric",
    "phase568_route_metric_checkpoint": (
        str(METRIC_CHECKPOINT) if variant == "metric" else None
    ),
    "phase568_route_metric_train_episode_indices": [0, 63],
    "phase568_route_metric_selection_episode_indices": [64, 71],
    "development_split": split,
    "development_tasks": list(WEAK_TASKS),
    "preregistered_acceptance": {
        "aggregate_successes": "metric_strictly_greater_than_baseline",
        "maximum_allowed_per_task_success_drop": 1,
        "tie_policy": "retain_phase546_baseline",
        "heldout_allowed_only_after_calibration_pass": True,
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
