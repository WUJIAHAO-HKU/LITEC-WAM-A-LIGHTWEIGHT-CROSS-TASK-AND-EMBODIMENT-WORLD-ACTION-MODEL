#!/usr/bin/env python3
"""Strict train-calibrated observed-completion gate for SlideCabinet."""

from __future__ import annotations

import json
import os

import run_phase522_rlbench_slide_sparse_progress_gate as base


TASK = "slide_cabinet_open"
SPLIT = os.environ.get("PHASE587_SPLIT", "calibration").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE587_SPLIT must be calibration or heldout")

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-pull-completion",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase587-slide-observed-completion-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "development_split": SPLIT,
    "closed_loop_gate_episode_indices": (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    ),
    "observed_pull_completion": {
        "maximum_extension_m": 0.04,
        "maximum_step_m": 0.004,
        "attached_handle_distance_m": 0.03,
        "short_pull_distance_m": 0.06,
        "threshold_source_episode_indices": [0, 63],
    },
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
