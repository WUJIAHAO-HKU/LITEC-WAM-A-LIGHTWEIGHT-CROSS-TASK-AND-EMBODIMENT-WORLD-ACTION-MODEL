#!/usr/bin/env python3
"""Episode30 probe with physical cursor, side entry, and RGB-D alignment."""

from __future__ import annotations

import run_phase1020_rlbench_slide52_dual_consistency_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-forced-route-index", "30",
        "--trajectory-route-observation-progress-forward-only-route-indices", "20", "30",
        "--trajectory-route-slide-pose-gated-forward-route-indices", "30",
        "--trajectory-route-slide-wide-recovery-route-indices", "3", "9", "30",
        "--trajectory-route-slide-pose-gated-yaw-offset-rad", "0.0",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1025-slide30-full-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1025_slide30_full_gate": {
        "task": "slide_cabinet_open", "seed": 730079,
        "forced_train_route": 30,
        "pose_gated": True, "side_entry_lead_frames": 21,
        "handle_candidate_score": "train-center-distance+0.5*wrist-distance",
        "handle_to_gripper_prior": "selected-train-route-exact-world-offset",
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
