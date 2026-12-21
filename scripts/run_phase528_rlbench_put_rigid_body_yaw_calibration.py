#!/usr/bin/env python3
"""Calibrate rigid body-centre/yaw transformed PutUmbrella grasp routing."""

from __future__ import annotations

import run_phase527_rlbench_put_body_yaw_calibration as phase527


phase527.runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase528-put-rigid-body-yaw-calibration.v1"
)
phase527.runner.POLICY_METADATA_EXTRA = {
    **phase527.runner.POLICY_METADATA_EXTRA,
    "grasp_transform": "rigid_body_center_yaw_to_gripper",
}


if __name__ == "__main__":
    phase527.runner.main()
