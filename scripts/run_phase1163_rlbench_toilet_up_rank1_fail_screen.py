#!/usr/bin/env python3
"""Screen the second-nearest train-only ToiletSeatUp route on the lone gate failure."""

from __future__ import annotations

import run_phase1145_rlbench_toilet_up_fixed_gate_baseline as base


runner = base.runner
runner.SEEDS = (730079,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + ["--trajectory-route-rank", "1"]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1163-toilet-up-rank1-fail-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1163_rank1_fail_screen": {
        "fixed_state_episode_index": 79,
        "retrieval_rank_zero_based": 1,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
