#!/usr/bin/env python3
"""Fixed-state probe of rank-2 Slide route with a train-bounded terminal pull."""

from __future__ import annotations

import run_phase990_rlbench_slide52_rank2_forward_probe as base


TASK = base.TASK
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # Route 56 reaches the demonstrated release pose while the cabinet joint is
    # still just short of its 60 mm success threshold.  Reuse the existing
    # train-bounded 20 mm pull extension, scoped only to this selected route.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-wide-recovery-route-indices",
        "3",
        "9",
        "56",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase991-slide52-rank2-terminal-extension-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase991_slide_rank2_terminal_extension_probe": {
        "task": TASK,
        "seed": 730079,
        "retrieval_rank": 2,
        "selected_train_route": 56,
        "forward_only_route_indices": [20, 56],
        "terminal_pull_extension_m": 0.020,
        "terminal_pull_extension_route_indices": [3, 9, 56],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
