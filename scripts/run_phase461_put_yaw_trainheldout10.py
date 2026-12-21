#!/usr/bin/env python3
"""Ten-seed train-heldout PutUmbrella visual grasp-yaw evaluation."""

from __future__ import annotations

import run_phase449_put_direct_tip_seed81 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase461_rlbench_put_yaw_trainheldout10"
runner.SEEDS = tuple(range(730080, 730090))
runner.PARALLEL = 8
runner.PORT_BASE = 20320
runner.DISPLAY_BASE = 3320
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-grasp-yaw-alignment",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
