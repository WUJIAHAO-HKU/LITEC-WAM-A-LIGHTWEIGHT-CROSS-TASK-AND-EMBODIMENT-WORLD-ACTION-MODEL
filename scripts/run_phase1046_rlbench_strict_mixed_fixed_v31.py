#!/usr/bin/env python3
"""Full MT15 gate with verified fixed reset states for drift-prone tasks."""

from __future__ import annotations

import shlex

import run_phase1044_rlbench_strict_composite_v31_slide_se2 as base


runner = base.runner
parent_evaluation_shell = runner.evaluation_shell
VERIFIED_STATE_BANKS = {
    "slide_cabinet_open": runner.ROOT / "results/phase883_rlbench_slide_state_bank",
    "open_fridge": runner.ROOT / "results/phase784_rlbench_open_fridge_state_bank",
}


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    state_bank = VERIFIED_STATE_BANKS.get(task)
    if state_bank is not None:
        command += " --state-bank-root " + shlex.quote(str(state_bank))
    return command


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1046-strict-mixed-fixed-v31.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1046_verified_reset_protocol": {
        "fixed_state_tasks": {
            task: str(path) for task, path in VERIFIED_STATE_BANKS.items()
        },
        "reason": "byte-verified reset replay for empirically drift-prone tasks",
        "other_tasks": "unchanged Phase913 protocol",
        "slide_fixed_baseline_successes": 7,
        "slide_fixed_candidate_successes": 8,
        "open_fridge_fixed_unchanged_policy_successes": 4,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    for path in VERIFIED_STATE_BANKS.values():
        if not path.exists():
            raise FileNotFoundError(path)
    runner.main()
