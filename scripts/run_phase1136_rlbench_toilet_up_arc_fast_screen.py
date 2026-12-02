#!/usr/bin/env python3
"""Fast terminal screen on the two fixed ToiletSeatUp selection failures."""

from __future__ import annotations

import run_phase1135_rlbench_toilet_up_arc_selection as base


runner = base.runner
runner.SEEDS = (730065, 730066)
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 120")


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1136-toilet-up-arc-fast-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1136_fast_failure_screen": {
        "selection_failure_seeds": [730065, 730066],
        "screen_max_steps": 120,
        "purpose": "discard terminal margins that cannot rescue either fixed failure",
        "not_an_acceptance_gate": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
