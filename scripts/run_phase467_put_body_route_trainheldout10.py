#!/usr/bin/env python3
"""Ten-seed PutUmbrella train-only body-geometry route evaluation."""

from __future__ import annotations

import run_phase449_put_direct_tip_seed81 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase467_rlbench_put_body_route_trainheldout10"
runner.SEEDS = tuple(range(730080, 730090))
runner.PARALLEL = 8
runner.PORT_BASE = 20400
runner.DISPLAY_BASE = 3500
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-body-route-alignment",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard):
    return parent_evaluation_shell(task, seed, port, display, shard).replace(
        "--max-steps 400", "--max-steps 250"
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    runner.main()
