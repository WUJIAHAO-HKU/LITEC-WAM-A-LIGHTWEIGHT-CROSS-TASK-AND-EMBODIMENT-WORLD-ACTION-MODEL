#!/usr/bin/env python3
"""Screen Put recovery while isolating unreliable live tip corrections."""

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
    # The Phase1223 trace showed that the geometric endpoint was sensible,
    # then an ill-conditioned online tip estimate displaced it by >50 mm and
    # drove the carried umbrella below the demonstrated release height.  Keep
    # the learned grasp recovery and train-only matched endpoint, but ablate
    # only that unreliable live terminal correction path.
    command = _without(command, "--trajectory-route-put-online-tip-servo")
    command = _without(command, "--trajectory-route-put-carry-tip-memory")
    command = _without(command, "--trajectory-route-put-direct-tip-alignment")
    command = _without(
        command, "--trajectory-route-put-visual-insertion-depth", value_count=1
    )
    return command


runner.policy_command = policy_command
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1224_rlbench_put_geometric_terminal_screen"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1224-put-geometric-terminal-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1224_put_geometric_terminal_isolation": {
        "selection_episode_index": 68,
        "learned_grasp_recovery_preserved": True,
        "train_only_matched_release_geometry_preserved": True,
        "online_tip_servo_enabled": False,
        "carry_tip_memory_enabled": False,
        "direct_tip_alignment_enabled": False,
        "visual_insertion_depth_m": 0.0,
        "reason": "phase1223 live tip correction exceeded 50 mm after a stable matched endpoint",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
