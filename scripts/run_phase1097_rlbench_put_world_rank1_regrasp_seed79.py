#!/usr/bin/env python3
"""Screen a world-triggered next-nearest-route regrasp on failed Put seed 79."""

from __future__ import annotations

import run_phase1096_rlbench_put_world_regrasp_seed79 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-regrasp-alternate-rank",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1097-put-world-rank1-regrasp-seed79.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1097_world_rank1_regrasp_screen": {
        "task": base.base.base.TASK,
        "seed": 730079,
        "parent_success": False,
        "retry_route_rank": 1,
        "selection_signal": "policy-visible_current_front_wrist_rgbd",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.base.base.EXPERT.exists():
        raise FileNotFoundError(base.base.base.EXPERT)
    runner.main()
