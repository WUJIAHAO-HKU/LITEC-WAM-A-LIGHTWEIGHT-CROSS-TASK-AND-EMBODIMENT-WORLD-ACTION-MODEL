#!/usr/bin/env python3
"""Calibration gate for windowed RGB-D-relocated Plug regrasp."""

from __future__ import annotations

import run_phase723_rlbench_plug_carry_offset_calibration as base


runner = base.runner
CANDIDATE_RUNTIME = runner.ROOT / "scripts/run_eiwam_rlbench_phase737_candidate.py"
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(CANDIDATE_RUNTIME)
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase737-plug-visual-regrasp-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_silver_tip_visual_regrasp_v2": {
        "absence_consecutive_frames": 3,
        "alignment_observation_frames": 3,
        "maximum_alignment_shift_m": 0.04,
        "maximum_regrasps": 1,
        "sampling_window": "alignment_minus_18_through_alignment",
        "sampling_phase_independent": True,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
