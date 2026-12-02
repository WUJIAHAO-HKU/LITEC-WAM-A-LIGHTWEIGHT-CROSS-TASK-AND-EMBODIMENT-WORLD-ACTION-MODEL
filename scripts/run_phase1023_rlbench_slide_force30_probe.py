#!/usr/bin/env python3
"""Fixed-state diagnostic of successful train-only Slide episode30."""

from __future__ import annotations

import run_phase989_rlbench_slide52_rank2_probe as base


runner = base.runner
parent_policy_command = base.parent_policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-forced-route-index", "30",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1023-slide-force30.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1023_slide_force30": {
        "task": "slide_cabinet_open", "seed": 730079,
        "forced_train_route": 30,
        "rationale": "nearest train grasp geometry and Phase913 successful route family",
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
