#!/usr/bin/env python3
"""Screen one-shot visually referenced regrasp with route-cursor resumption."""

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
        "--learned-contact-recovery-max-triggers", "1",
        "--learned-contact-recovery-weight", "1.0",
    ]


runner.policy_command = policy_command
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1214_rlbench_open_fridge_oneshot_regrasp_screen"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1214-open-fridge-oneshot-regrasp-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1214_oneshot_regrasp": {
        "checkpoint": str(REGRASP),
        "training_episode_indices": [0, 63],
        "selection_episode_index": 68,
        "recovery_horizon": 8,
        "per_step_gripper_prediction": True,
        "decoder": "one-shot live-pose to visual-reference regrasp then aligned route continuation",
        "reference": "stabilized policy-visible RGB-D progress estimate",
        "threshold": 0.80,
        "minimum_route_deviation_m": 0.006,
        "route_progress_support": [0.45, 0.75],
        "minimum_visual_or_cursor_stall_count": 12,
        "maximum_recovery_triggers": 1,
        "resume_cursor_after_recovery": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
