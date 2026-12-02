#!/usr/bin/env python3
"""Full 120-rollout fixed-reset-state evaluation of EI-WAM v31."""

from __future__ import annotations

import shlex

import run_phase1044_rlbench_strict_composite_v31_slide_se2 as base


runner = base.runner
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase782_rlbench_dev_state_bank"


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1045-fixed120-v31-slide-se2.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1045_fixed_reset_state_protocol": {
        "state_bank": str(STATE_BANK),
        "tasks": 15,
        "seeds_per_task": 8,
        "entries": 120,
        "evaluator_only": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
