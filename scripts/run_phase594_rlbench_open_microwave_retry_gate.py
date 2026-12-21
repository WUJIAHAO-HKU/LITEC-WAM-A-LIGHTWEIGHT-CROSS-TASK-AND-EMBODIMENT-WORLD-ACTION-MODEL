#!/usr/bin/env python3
"""Strict one-replay OpenMicrowave recovery gate with observation diagnostics."""

from __future__ import annotations

import json
import os

import run_phase546_rlbench_strict_composite_gate_v2 as base


TASK = "open_microwave"
SPLIT = os.environ.get("PHASE594_SPLIT", "calibration").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE594_SPLIT must be calibration or heldout")

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-microwave-original-route-retry",
        "--trajectory-route-open-microwave-outcome-diagnostics",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase594-open-microwave-retry-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "development_split": SPLIT,
    "closed_loop_gate_episode_indices": (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    ),
    "open_microwave_original_route_retry": {
        "maximum_replays": 1,
        "trigger": "terminal_without_environment_success",
        "simulator_privileged_state_used": False,
    },
    "open_microwave_action_identical_observation_diagnostics": True,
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
