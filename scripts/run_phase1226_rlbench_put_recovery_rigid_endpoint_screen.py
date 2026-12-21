#!/usr/bin/env python3
"""Screen a consistent rigid body transform for recovered Put grasps."""

from __future__ import annotations

from pathlib import Path

import run_phase1225_rlbench_put_recovery_matched_endpoint_screen as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    command = parent_policy_command(adapter, port)
    command.append("--trajectory-route-put-grasp-yaw-alignment")
    return command


runner.policy_command = policy_command
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1226_rlbench_put_recovery_rigid_endpoint_screen"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1226-put-recovery-rigid-endpoint-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1226_put_recovery_rigid_endpoint": {
        "selection_episode_index": 68,
        "learned_grasp_recovery_preserved": True,
        "body_axis_rigid_yaw_alignment_enabled": True,
        "matched_release_geometry_preserved": True,
        "legacy_terminal_compensation_enabled": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
