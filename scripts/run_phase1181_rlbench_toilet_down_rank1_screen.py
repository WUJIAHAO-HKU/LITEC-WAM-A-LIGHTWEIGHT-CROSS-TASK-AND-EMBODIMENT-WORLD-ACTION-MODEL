#!/usr/bin/env python3
"""Screen the second-nearest train-only route on ToiletSeatDown's lone failure."""
from __future__ import annotations
import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base
runner = base.runner
runner.TASKS = ("toilet_seat_down",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command
def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + ["--trajectory-route-rank", "1"]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1181-toilet-down-rank1-screen.v1"
runner.POLICY_METADATA_EXTRA = {**runner.POLICY_METADATA_EXTRA, "phase1181_screen": {
    "task": "toilet_seat_down", "seed": 730079, "retrieval_rank_zero_based": 1,
    "maximum_train_episode_index": 63, "shared_body_frozen": True,
    "policy_privileged_state_used": False, "official_validation_data_used": False,
    "sealed_test_data_used": False}}
if __name__ == "__main__": runner.main()
