#!/usr/bin/env python3
"""Fixed-state top-1 Slide route probe with route-52 forward-only anchoring."""

from __future__ import annotations

import run_phase989_rlbench_slide52_rank2_probe as base


runner = base.runner
parent_policy_command = base.parent_policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "--trajectory-route-observation-progress-forward-only-route-indices",
        "20",
        "52",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1005-slide52-forward-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1005_slide52_forward_probe": {
        "task": base.TASK, "seed": 730079, "retrieval_rank": 0,
        "selected_train_route": 52, "max_step_m": 0.040,
        "forward_only_route_indices": [20, 52],
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
