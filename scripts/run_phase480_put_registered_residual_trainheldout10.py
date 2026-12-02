#!/usr/bin/env python3
"""Ten-seed train-heldout screen of registered-axis residual carry servo."""

from __future__ import annotations

import run_phase470_put_carry_priority_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase480_rlbench_put_registered_residual_trainheldout10"
runner.PARALLEL = 3
runner.PORT_BASE = 20640
runner.DISPLAY_BASE = 3740
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-wrist-carry-servo",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
