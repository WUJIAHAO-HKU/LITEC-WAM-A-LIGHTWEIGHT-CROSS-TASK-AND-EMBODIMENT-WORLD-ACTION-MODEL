#!/usr/bin/env python3
"""Screen the visually referenced geometric regrasp decoder on one selection seed."""

from __future__ import annotations

from pathlib import Path

import run_phase980_rlbench_open_fridge_arc10mm_selection as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
REGRASP = ROOT / "results/phase1210_rlbench_open_fridge_regrasp_training/adapter_best.pt"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not REGRASP.is_file():
        raise FileNotFoundError(REGRASP)
    return parent_policy_command(adapter, port) + [
        "--learned-contact-recovery-checkpoint", str(REGRASP),
        "--learned-contact-recovery-tasks", "open_fridge",
        "--learned-contact-recovery-threshold", "0.80",
        "--learned-contact-recovery-min-deviation-m", "0.006",
        "--learned-contact-recovery-min-progress", "0.45",
        "--learned-contact-recovery-max-progress", "0.75",
        "--learned-contact-recovery-min-stall-count", "12",
        "--learned-contact-recovery-observed-progress-reference",
        "--learned-contact-recovery-geometric-regrasp",
        "--learned-contact-recovery-weight", "1.0",
    ]


runner.policy_command = policy_command
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1213_rlbench_open_fridge_geometric_regrasp_screen"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1213-open-fridge-geometric-regrasp-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1213_geometric_regrasp": {
        "checkpoint": str(REGRASP),
        "training_episode_indices": [0, 63],
        "excluded_unreachable_episode": 44,
        "selection_episode_index": 68,
        "recovery_horizon": 8,
        "per_step_gripper_prediction": True,
        "decoder": "live-pose to policy-visible visual-reference pose, then route continuation",
        "reference": "stabilized policy-visible RGB-D progress estimate",
        "threshold": 0.80,
        "minimum_route_deviation_m": 0.006,
        "route_progress_support": [0.45, 0.75],
        "minimum_visual_or_cursor_stall_count": 12,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
