#!/usr/bin/env python3
"""Screen learned terminal correction plus train-derived 2 mm insertion margin."""

from __future__ import annotations

import run_phase1295_rlbench_plug_terminal_correction_seed66 as base


runner = base.runner
runner.SEEDS = (730068,)
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-extension", "0.002",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1299-plug-correction-extension2-seed68.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1299_learned_correction_contact_margin": {
        "episode_indices": [68, 68],
        "baseline_phase1297_success": False,
        "terminal_extension_m": 0.002,
        "extension_derivation": "train-only positive axial residual p75 capped at 2 mm",
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
