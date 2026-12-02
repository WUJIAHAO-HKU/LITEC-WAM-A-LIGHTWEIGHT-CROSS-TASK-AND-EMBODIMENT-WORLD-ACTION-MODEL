#!/usr/bin/env python3
"""Late visual-progress-stall route recovery for OpenFridge fixed states."""

from __future__ import annotations

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-stall-recovery",
        "--trajectory-route-observation-progress-stall-recovery-tasks",
        TASK,
        "--trajectory-route-observation-progress-reset-on-alternate-tasks",
        TASK,
        "--trajectory-route-observation-progress-task-stall-min-step",
        f"{TASK}=250",
        "--trajectory-route-observation-progress-stall-window",
        "32",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase900-open-fridge-visual-stall-route.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase900_open_fridge_visual_stall_route": {
        "task": TASK,
        "signal": "nested-train-only RGB-D visual progress plateau",
        "minimum_policy_step": 250,
        "minimum_step_source": "optimization episodes 0-63 trajectory-length p95=239",
        "stall_window": 32,
        "recovery": "next retrieved optimization-only trajectory",
        "reset_progress_on_alternate": True,
        "maximum_train_episode_index": 63,
        "state_bank": str(base.STATE_BANK),
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
