#!/usr/bin/env python3
"""Screen a 30 mm train-direction terminal extension on ToiletSeatDown."""
from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base

runner = base.runner
runner.TASKS = ("toilet_seat_down",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-terminal-extension", "0.030",
        "--trajectory-route-terminal-extension-tasks", "toilet_seat_down",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1186-toilet-down-terminal30-screen.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1186_screen": {
    "task": "toilet_seat_down", "seed": 730079,
    "terminal_extension_m": 0.030,
    "extension_source": "selected_train_route_terminal_direction",
    "maximum_train_episode_index": 63, "shared_body_frozen": True,
    "policy_privileged_state_used": False, "official_validation_data_used": False,
    "sealed_test_data_used": False}}

if __name__ == "__main__":
    runner.main()
