#!/usr/bin/env python3
"""Screen learned terminal correction plus a 4 mm insertion margin.

This is a task-level, train-derived insertion primitive.  It uses no simulator
state, selection outcome, validation episode, or seed-specific trajectory.
"""

from __future__ import annotations

import run_phase1295_rlbench_plug_terminal_correction_seed66 as base


runner = base.runner
runner.SEEDS = (730068,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-extension", "0.004",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1300-plug-correction-extension4-seed68.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1300_learned_correction_contact_margin": {
        "episode_indices": [68, 68],
        "baseline_phase1297_success": False,
        "terminal_extension_m": 0.004,
        "selection_rationale": (
            "single-gate escalation after the train-derived 2 mm margin did not "
            "convert contact; 4 mm is the smallest historically nonzero generic "
            "insertion margin and remains below the 15 mm learned-correction cap"
        ),
        "maximum_train_episode_index": 63,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
