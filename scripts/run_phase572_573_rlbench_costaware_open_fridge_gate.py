#!/usr/bin/env python3
"""Strict two-stage OpenFridge gate for the Phase571 cost-aware metric."""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as phase546


runner = phase546.runner
TASK = "open_fridge"
CHECKPOINT = (
    runner.ROOT
    / "results/phase571_rlbench_strict64_costaware_route_metric/metric.pt"
)
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}

variant = os.environ.get("PHASE572_VARIANT", "").strip().lower()
split = os.environ.get("PHASE572_SPLIT", "").strip().lower()
if variant not in {"baseline", "costaware"}:
    raise ValueError("PHASE572_VARIANT must be baseline or costaware")
if split not in SPLITS:
    raise ValueError("PHASE572_SPLIT must be calibration or heldout")
if variant == "costaware" and not CHECKPOINT.is_file():
    raise FileNotFoundError(CHECKPOINT)

runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[split]
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase572-573-costaware-open-fridge-"
    f"{split}-{variant}.v1"
)
parent_policy_command = phase546.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    if variant == "costaware":
        command += ["--trajectory-route-metric-checkpoint", str(CHECKPOINT)]
    return command


runner.policy_command = policy_command
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase571_costaware_route_metric_enabled": variant == "costaware",
    "phase571_checkpoint": str(CHECKPOINT) if variant == "costaware" else None,
    "phase571_parameter_count": 277504,
    "phase571_open_fridge_blend_alpha": 0.5 if variant == "costaware" else 0.0,
    "development_split": split,
    "development_tasks": [TASK],
    "preregistered_acceptance": {
        "successes": "costaware_strictly_greater_than_baseline",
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
