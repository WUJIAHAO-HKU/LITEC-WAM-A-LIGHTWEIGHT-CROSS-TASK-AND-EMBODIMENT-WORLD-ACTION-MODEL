#!/usr/bin/env python3
"""Screen one world-expert-triggered bounded regrasp on failed Put seed 79."""

from __future__ import annotations

import run_phase1090_rlbench_put_dualview_delta_seed79 as base


runner = base.runner
parent_policy_command = base.base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-regrasp",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1096-put-world-regrasp-seed79.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1096_world_predicted_regrasp_screen": {
        "task": base.base.TASK,
        "seed": 730079,
        "parent_success": False,
        "trigger": "two consecutive phase0>=0.98 and release_probability<=0.01",
        "retries": 1,
        "route_transform": "reuse_observation_selected_train_route",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.base.EXPERT.exists():
        raise FileNotFoundError(base.base.EXPERT)
    runner.main()
