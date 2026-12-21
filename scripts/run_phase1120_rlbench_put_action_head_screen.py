#!/usr/bin/env python3
"""One-seed selection screen for the PutUmbrella world-action pulse."""

from __future__ import annotations

from pathlib import Path

import run_phase1118_rlbench_put_selection_baseline as base


runner = base.runner
runner.SEEDS = (730068,)
parent_policy_command = base.runner.policy_command
EXPERT = Path(
    "results/phase1119_rlbench_put_world_action_expert/seed_20260971/"
    "expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-dualview-delta-expert",
        str(EXPERT.resolve()),
        "--trajectory-route-put-dualview-action-head",
        "--trajectory-route-put-dualview-action-max-steps",
        "2",
        "--trajectory-route-put-dualview-action-weight",
        "1.0",
        "--trajectory-route-put-dualview-action-max-step",
        "0.012",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1120-put-action-head-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1120_put_world_action_screen": {
        "screen_seed": 730068,
        "screen_split": "offline_selection_64_71",
        "expert_seed": 20260971,
        "action_pulses": 2,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not EXPERT.exists():
        raise FileNotFoundError(EXPERT)
    runner.main()
