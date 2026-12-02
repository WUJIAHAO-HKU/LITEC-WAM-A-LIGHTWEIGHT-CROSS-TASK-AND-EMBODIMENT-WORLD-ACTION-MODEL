#!/usr/bin/env python3
"""Full MT15 replay with the Phase777-approved OpenFridge object-frame head."""

from __future__ import annotations

import os

import run_phase714_rlbench_strict_composite_v22 as base


VARIANT = os.environ.get("PHASE778_VARIANT", "broad").strip().lower()
if VARIANT not in {"mean", "broad"}:
    raise ValueError("PHASE778_VARIANT must be mean or broad")
runner = base.runner
parent_policy_command = base.policy_command
RIDGE = (
    runner.ROOT / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / f"open_fridge_grasp_ridge_{VARIANT}.npz"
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


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase778-strict-composite-object-frame.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase778_open_fridge_object_frame": {
        "variant": VARIANT,
        "artifact": str(RIDGE),
        "maximum_apply_norm_m": 0.003,
        "shared_body_frozen": True,
        "development_episode_indices": [72, 79],
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
