#!/usr/bin/env python3
"""Fixed-state selection screen for the train-only Plug world-action head."""

from __future__ import annotations

import shlex

import run_phase1109_rlbench_plug_world_action_screen as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))
STATE_BANK = runner.ROOT / "results/phase1147_rlbench_plug_state_bank"
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 120"
    ) + " --state-bank-root " + shlex.quote(str(STATE_BANK))


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1149-plug-world-action-fixed-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1149_fixed_selection": {
        "state_bank": str(STATE_BANK),
        "offline_selection_episode_indices": [64, 71],
        "screen_max_steps": 120,
        "maximum_train_route_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
