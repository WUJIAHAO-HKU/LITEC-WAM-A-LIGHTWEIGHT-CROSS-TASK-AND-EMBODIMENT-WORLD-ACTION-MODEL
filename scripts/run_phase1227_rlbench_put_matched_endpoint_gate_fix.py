#!/usr/bin/env python3
"""Validate matched-geometry XYZ release authorization after grasp recovery."""

from __future__ import annotations

from pathlib import Path

import run_phase1225_rlbench_put_recovery_matched_endpoint_screen as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
runner = base.runner
runner.SEEDS = (730068,)
runner.policy_command = base.policy_command
runner.OUT = ROOT / "results/phase1227_rlbench_put_matched_endpoint_gate_fix"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1227-put-matched-endpoint-gate-fix.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1227_put_matched_endpoint_gate_fix": {
        "selection_episode_index": 68,
        "matched_geometry_counts_as_xyz_endpoint": True,
        "matched_geometry_can_authorize_stable_release": True,
        "legacy_xy_search_after_matched_endpoint": False,
        "learned_grasp_recovery_preserved": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
