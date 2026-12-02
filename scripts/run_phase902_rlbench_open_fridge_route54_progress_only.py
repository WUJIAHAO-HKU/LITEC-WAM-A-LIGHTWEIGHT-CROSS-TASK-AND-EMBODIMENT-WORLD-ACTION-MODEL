#!/usr/bin/env python3
"""Route-54-only visual-progress recovery with legacy cursor recovery isolated."""

from __future__ import annotations

import run_phase900_rlbench_open_fridge_visual_stall_route as base


TASK = "open_fridge"
ROUTE_INDEX = 54
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-stall-recovery-route-indices",
        str(ROUTE_INDEX),
        # Keep the accepted legacy cursor recovery available for SlideCabinet,
        # but prevent it from bypassing the OpenFridge route mask above.
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        "slide_cabinet_open",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase902-open-fridge-route54-progress-only.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase902_open_fridge_route54_progress_only": {
        "task": TASK,
        "optimization_only_route_indices": [ROUTE_INDEX],
        "legacy_cursor_stall_disabled_for_task": True,
        "minimum_policy_step": 250,
        "stall_window": 32,
        "state_bank": str(base.base.STATE_BANK),
        "maximum_train_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
