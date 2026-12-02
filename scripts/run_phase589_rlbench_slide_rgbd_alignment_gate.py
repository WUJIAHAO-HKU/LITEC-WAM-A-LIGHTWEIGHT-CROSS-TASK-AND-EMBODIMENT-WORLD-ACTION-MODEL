#!/usr/bin/env python3
"""Strict SlideCabinet RGB-D pregrasp alignment variants."""

from __future__ import annotations

import json
import os

import run_phase522_rlbench_slide_sparse_progress_gate as base


TASK = "slide_cabinet_open"
SPLIT = os.environ.get("PHASE589_SPLIT", "calibration").strip().lower()
VARIANT = os.environ.get("PHASE589_VARIANT", "reference").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE589_SPLIT must be calibration or heldout")
if VARIANT not in {"reference", "global_train_prior"}:
    raise ValueError("PHASE589_VARIANT must be reference or global_train_prior")

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-observed-pull-completion",
        "--trajectory-route-slide-outcome-diagnostics",
    ]
    if VARIANT == "global_train_prior":
        command += [
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase589-slide-rgbd-{VARIANT}-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "development_split": SPLIT,
    "closed_loop_gate_episode_indices": (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    ),
    "slide_rgbd_alignment_variant": VARIANT,
    "slide_rgbd_alignment_max_shift_m": (
        0.035 if VARIANT == "reference" else 0.08
    ),
    "slide_alignment_statistics_episode_indices": [0, 63],
    "slide_observed_pull_completion": True,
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
