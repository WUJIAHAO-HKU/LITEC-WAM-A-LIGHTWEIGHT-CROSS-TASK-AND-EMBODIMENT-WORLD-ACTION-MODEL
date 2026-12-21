#!/usr/bin/env python3
"""Full selection gate for the train-only three-step OpenFridge recovery head."""

from __future__ import annotations

from pathlib import Path

import run_phase829_rlbench_strict_composite_v26_taskisolated as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RECOVERY = ROOT / "results/phase880_rlbench_temporal_recovery_v3/adapter_best.pt"
TASK = "open_fridge"

runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not RECOVERY.is_file():
        raise FileNotFoundError(RECOVERY)
    return parent_policy_command(adapter, port) + [
        "--learned-contact-recovery-checkpoint", str(RECOVERY),
        "--learned-contact-recovery-tasks", TASK,
        "--learned-contact-recovery-threshold", "0.50",
        "--learned-contact-recovery-min-deviation-m", "0.004",
        "--learned-contact-recovery-min-progress", "0.20",
        "--learned-contact-recovery-max-progress", "0.88",
        "--learned-contact-recovery-weight", "1.0",
    ]


runner.policy_command = policy_command
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730064, 730072))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase881-temporal-recovery-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase881_temporal_contact_recovery": {
        "checkpoint": str(RECOVERY),
        "task": TASK,
        "parameters": 19472,
        "recovery_horizon": 3,
        "threshold": 0.50,
        "minimum_route_deviation_m": 0.004,
        "minimum_route_progress": 0.20,
        "maximum_route_progress": 0.88,
        "weight": 1.0,
        "optimization_episode_indices": [0, 13],
        "train_holdout_episode_indices": [14, 15],
        "selection_episode_indices": [64, 71],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
