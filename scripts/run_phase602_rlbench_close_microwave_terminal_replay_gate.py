#!/usr/bin/env python3
"""Strict task-isolated terminal replay gate for CloseMicrowave."""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as base


TASK = "close_microwave"
SPLIT = os.environ.get("PHASE602_SPLIT", "calibration").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE602_SPLIT must be calibration or heldout")

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-terminal-rewind-after", "8",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase602-close-microwave-terminal-replay-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "development_split": SPLIT,
    "closed_loop_gate_episode_indices": (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    ),
    "close_microwave_terminal_replay": {
        "trigger_dwell_steps": 8,
        "rewind_rule": "max(12, search_ahead + lookahead + 2)",
        "maximum_replays": "bounded_by_episode_horizon",
        "source": "selected_train_only_route",
    },
    "non_close_microwave_policy_changed": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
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
