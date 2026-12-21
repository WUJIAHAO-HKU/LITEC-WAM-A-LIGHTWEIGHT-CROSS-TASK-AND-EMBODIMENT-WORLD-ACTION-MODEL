#!/usr/bin/env python3
"""Eight-state validation of PutUmbrella sparse-body recovery on the latest body."""

from __future__ import annotations

import run_phase911_rlbench_put_sparse_body_seed72 as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase912-put-sparse-body-paired8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase912_put_sparse_body_paired8": {
        "task": base.TASK,
        "screened_success_seed": 730072,
        "screened_success_steps": 79,
        "seeds": list(runner.SEEDS),
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
