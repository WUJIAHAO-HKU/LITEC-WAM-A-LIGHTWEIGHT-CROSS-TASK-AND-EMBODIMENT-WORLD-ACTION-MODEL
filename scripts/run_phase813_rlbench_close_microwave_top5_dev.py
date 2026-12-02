#!/usr/bin/env python3
"""Development gate for observation-triggered CloseMicrowave route retries."""

from __future__ import annotations

import run_phase808_rlbench_strict_composite_v23_tasklocal_clean as base


TASK = "close_microwave"
runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "5",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase813-close-microwave-top5-dev.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase813_close_microwave_observation_retry": {
        "task": TASK,
        "alternate_after_policy_steps": 12,
        "maximum_train_route_candidates": 5,
        "maximum_train_route_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
