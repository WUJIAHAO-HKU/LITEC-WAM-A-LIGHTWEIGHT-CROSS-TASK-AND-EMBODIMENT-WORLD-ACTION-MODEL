#!/usr/bin/env python3
"""Strict calibration of the symmetric bounded Plug insertion search."""

from __future__ import annotations

import run_phase549_rlbench_plug_insertion_search_calibration as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase699-plug-symmetric-insertion-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "symmetric_bounded_insertion_search": {
        "translation_radii_m": [0.0025, 0.005],
        "socket_face_axes": ["lateral", "vertical"],
        "yaw_offsets_rad": [-0.035, 0.035],
        "maximum_attempts": 10,
        "trigger": "post_release_task_continuation",
        "calibration_episode_indices": [72, 75],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
