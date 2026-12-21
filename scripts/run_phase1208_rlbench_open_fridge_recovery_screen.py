#!/usr/bin/env python3
"""One-seed selection screen for the expanded OpenFridge recovery expert."""

from __future__ import annotations

from pathlib import Path

import run_phase980_rlbench_open_fridge_arc10mm_selection as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RECOVERY = (
    ROOT
    / "results/phase1207_rlbench_open_fridge_filtered_recovery_training/adapter_screen_snapshot.pt"
)
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not RECOVERY.is_file():
        raise FileNotFoundError(RECOVERY)
    return parent_policy_command(adapter, port) + [
        "--learned-contact-recovery-checkpoint", str(RECOVERY),
        "--learned-contact-recovery-tasks", "open_fridge",
        "--learned-contact-recovery-threshold", "0.80",
        "--learned-contact-recovery-min-deviation-m", "0.006",
        "--learned-contact-recovery-min-progress", "0.50",
        "--learned-contact-recovery-max-progress", "0.75",
        "--learned-contact-recovery-min-stall-count", "12",
        "--learned-contact-recovery-weight", "1.0",
    ]


runner.policy_command = policy_command
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1208_rlbench_open_fridge_recovery_screen"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1208-open-fridge-recovery-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1208_trainonly_recovery_screen": {
        "checkpoint": str(RECOVERY),
        "parameters": 19472,
        "training_episode_indices": [0, 63],
        "excluded_unreachable_episode": 44,
        "selection_episode_index": 68,
        "threshold": 0.80,
        "minimum_route_deviation_m": 0.006,
        "route_progress_support": [0.50, 0.75],
        "minimum_visual_or_cursor_stall_count": 12,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
