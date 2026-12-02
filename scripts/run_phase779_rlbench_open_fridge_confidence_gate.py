#!/usr/bin/env python3
"""Eight-seed development replay for confidence-gated object-frame alignment."""

from __future__ import annotations

import run_phase714_rlbench_strict_composite_v22 as base


TASK = "open_fridge"
runner = base.runner
parent_policy_command = base.policy_command
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    deployed = str(runner.ROOT / "scripts/run_eiwam_rlbench.py")
    candidate = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase769_candidate.py")
    command[command.index(deployed)] = candidate
    return command + [
        "--trajectory-route-open-fridge-grasp-ridge", str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift", "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm", "0.003",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase779-open-fridge-confidence-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase779_open_fridge_confidence_gate": {
        "artifact": str(RIDGE),
        "maximum_apply_norm_m": 0.003,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
