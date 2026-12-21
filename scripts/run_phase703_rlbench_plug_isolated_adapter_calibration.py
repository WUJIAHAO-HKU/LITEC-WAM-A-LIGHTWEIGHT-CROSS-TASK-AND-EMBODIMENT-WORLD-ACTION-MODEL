#!/usr/bin/env python3
"""Strict closed-loop calibration of the selected Plug-only low-rank adapter."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TASK = "plug_charger_in_power_supply"
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase703-plug-isolated-adapter-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    "shared_backbone_frozen": True,
    "task_action_up_only": True,
    "adapter_training_episode_indices": [0, 63],
    "adapter_selection_episode_indices": [64, 71],
    "selected_training_seed": 20260917,
    "calibration_episode_indices": [72, 75],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
