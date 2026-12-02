#!/usr/bin/env python3
"""Full MT15 replay with accepted Slide, Microwave, and Plug recovery."""

from __future__ import annotations

import run_phase596_rlbench_strict_composite_v4 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-search",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase597-strict-composite-v5.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_observation_driven_insertion_search": {
        "calibration_successes": 1,
        "calibration_trials": 4,
        "calibration_baseline_successes": 0,
        "heldout_successes": 1,
        "heldout_trials": 4,
        "heldout_baseline_successes": 1,
        "calibration_summary": (
            "results/phase549_rlbench_plug_insertion_search_calibration/summary.json"
        ),
        "heldout_summary": (
            "results/phase550_rlbench_plug_insertion_search_heldout/summary.json"
        ),
    },
    "non_plug_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
