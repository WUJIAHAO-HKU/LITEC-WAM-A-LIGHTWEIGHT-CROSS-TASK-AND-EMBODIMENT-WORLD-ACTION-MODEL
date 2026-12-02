#!/usr/bin/env python3
"""Screen the full train-only Put recovery head on one selection seed."""

from __future__ import annotations

from pathlib import Path

import run_phase1118_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RECOVERY = ROOT / "results/phase1222_rlbench_put_contact_recovery_training/adapter_best.pt"
runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not RECOVERY.is_file():
        raise FileNotFoundError(RECOVERY)
    return parent_policy_command(adapter, port) + [
        "--learned-contact-recovery-checkpoint", str(RECOVERY),
        "--learned-contact-recovery-tasks", "put_umbrella_in_umbrella_stand",
        "--learned-contact-recovery-threshold", "0.80",
        "--learned-contact-recovery-min-deviation-m", "0.008",
        "--learned-contact-recovery-min-progress", "0.35",
        "--learned-contact-recovery-max-progress", "0.88",
        "--learned-contact-recovery-max-triggers", "1",
        "--learned-contact-recovery-max-step", "0.025",
        "--learned-contact-recovery-max-rotation", "0.12",
        "--learned-contact-recovery-weight", "1.0",
    ]


runner.policy_command = policy_command
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1223_rlbench_put_full_contact_recovery_screen"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1223-put-full-contact-recovery-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1223_put_full_contact_recovery": {
        "checkpoint": str(RECOVERY),
        "recovery_training_episode_indices": [0, 55],
        "offline_holdout_episode_indices": [56, 63],
        "selection_episode_index": 68,
        "paired_samples_after_filtering": 1866,
        "recovery_horizon": 3,
        "confidence_threshold": 0.80,
        "minimum_route_deviation_m": 0.008,
        "route_progress_support": [0.35, 0.88],
        "maximum_recovery_triggers": 1,
        "maximum_translation_step_m": 0.025,
        "maximum_rotation_step_rad": 0.12,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
