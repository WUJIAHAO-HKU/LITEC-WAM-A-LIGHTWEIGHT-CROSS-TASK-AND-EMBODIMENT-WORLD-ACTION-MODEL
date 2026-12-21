#!/usr/bin/env python3
"""Privileged diagnosis of two failures and one success; never policy input."""

from __future__ import annotations

import run_phase470_put_carry_priority_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase472_rlbench_put_pose_diagnostic"
runner.SEEDS = (730085, 730086, 730089)
runner.PARALLEL = 3
runner.PORT_BASE = 20480
runner.DISPLAY_BASE = 3580
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task: str, seed: int, port: int, display: int, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "controlvla_eval/run_rlbench_eval.py",
        "controlvla_eval/run_rlbench_put_pose_diagnostic.py",
    )


runner.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    runner.main()
