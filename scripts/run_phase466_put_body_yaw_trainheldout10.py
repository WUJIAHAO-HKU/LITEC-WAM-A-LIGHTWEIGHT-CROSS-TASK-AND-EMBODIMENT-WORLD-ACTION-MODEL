#!/usr/bin/env python3
"""Ten-seed PutUmbrella body-axis yaw evaluation with a finite 250-step cap."""

from __future__ import annotations

import run_phase461_put_yaw_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase466_rlbench_put_body_yaw_trainheldout10"
runner.SEEDS = tuple(range(730080, 730090))
runner.PARALLEL = 8
runner.PORT_BASE = 20340
runner.DISPLAY_BASE = 3340
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task: str, seed: int, port: int, display: int, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 250"
    )


runner.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    runner.main()
