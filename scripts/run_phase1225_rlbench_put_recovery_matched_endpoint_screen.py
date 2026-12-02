#!/usr/bin/env python3
"""Screen learned Put grasp recovery with only matched terminal geometry."""

from __future__ import annotations

from pathlib import Path

import run_phase1223_rlbench_put_full_contact_recovery_screen as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
runner = base.runner
parent_policy_command = base.policy_command


def _without(command: list[str], option: str, value_count: int = 0) -> list[str]:
    result = list(command)
    while option in result:
        index = result.index(option)
        del result[index : index + 1 + value_count]
    return result


def policy_command(adapter: Path, port: int) -> list[str]:
    command = parent_policy_command(adapter, port)
    # Phase1223/1224 showed that learned grasp recovery already changes the
    # carried-object transform.  Applying the legacy fixed grasp compensation
    # afterwards double-corrects the release endpoint.  This screen keeps the
    # train-only matched stand-relative endpoint and release-height guard while
    # removing every legacy live/fixed terminal transform.
    for option in (
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-release-route-handle-geometry",
    ):
        command = _without(command, option)
    command = _without(
        command, "--trajectory-route-put-visual-insertion-depth", value_count=1
    )
    command = _without(
        command,
        "--trajectory-route-put-grasp-transform-compensation",
        value_count=3,
    )
    return command


runner.policy_command = policy_command
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1225_rlbench_put_recovery_matched_endpoint_screen"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1225-put-recovery-matched-endpoint-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1225_put_recovery_matched_endpoint": {
        "selection_episode_index": 68,
        "learned_grasp_recovery_preserved": True,
        "train_only_matched_release_geometry_preserved": True,
        "train_only_release_height_guard_preserved": True,
        "legacy_fixed_grasp_compensation_enabled": False,
        "legacy_live_terminal_alignment_enabled": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
