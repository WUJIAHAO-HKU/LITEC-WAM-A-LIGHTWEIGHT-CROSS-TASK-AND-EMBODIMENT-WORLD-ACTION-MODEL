#!/usr/bin/env python3
"""Ten-seed train-heldout screen of the second-ranked body-geometry route."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase481_rlbench_put_body_route_rank1_trainheldout10"
runner.PORT_BASE = 20680
runner.DISPLAY_BASE = 3780
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-rank", "1",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
