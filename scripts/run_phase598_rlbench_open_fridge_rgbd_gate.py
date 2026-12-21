#!/usr/bin/env python3
"""Strict train-only OpenFridge RGB-D alignment variants."""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as base


TASK = "open_fridge"
SPLIT = os.environ.get("PHASE598_SPLIT", "calibration").strip().lower()
VARIANT = os.environ.get("PHASE598_VARIANT", "local").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE598_SPLIT must be calibration or heldout")
if VARIANT not in {"local", "coarse_local"}:
    raise ValueError("PHASE598_VARIANT must be local or coarse_local")

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-alignment",
    ]
    if VARIANT == "coarse_local":
        command += ["--trajectory-route-open-fridge-front-coarse-alignment"]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase598-open-fridge-{VARIANT}-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "development_split": SPLIT,
    "closed_loop_gate_episode_indices": (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    ),
    "open_fridge_rgbd_alignment_variant": VARIANT,
    "geometry_statistics_episode_indices": [0, 63],
    "geometry_audit": (
        "results/phase598_rlbench_open_fridge_trainonly_geometry/summary.json"
    ),
    "simulator_privileged_state_used": False,
}

parent_summarize = runner.summarize


def summarize(adapter, out):
    summary = parent_summarize(adapter, out)
    summary["protocol"]["closed_loop_gate_episode_indices"] = (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    )
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, out / "summary.json")
    return summary


runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
