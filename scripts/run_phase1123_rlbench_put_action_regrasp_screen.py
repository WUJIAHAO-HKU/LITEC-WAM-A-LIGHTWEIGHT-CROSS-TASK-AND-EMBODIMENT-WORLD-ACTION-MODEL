#!/usr/bin/env python3
"""Recovery-state-safe PutUmbrella world-action selection screen."""

from __future__ import annotations

import run_phase1122_rlbench_put_action_regrasp_screen as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1123-put-action-regrasp-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1123_recovery_state_isolation": {
        "action_head_disabled_during_regrasp_state_machine": True,
        "release_gate_disabled_during_regrasp_state_machine": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
