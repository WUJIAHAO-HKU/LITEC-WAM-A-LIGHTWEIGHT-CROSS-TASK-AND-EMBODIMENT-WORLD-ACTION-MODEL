#!/usr/bin/env python3
"""Three-seed high-transport wrist RGB-D carry-memory diagnostic."""

from __future__ import annotations

import run_phase472_put_pose_diagnostic as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase474_rlbench_put_high_carry_memory_diagnostic3"
runner.PORT_BASE = 20520
runner.DISPLAY_BASE = 3620
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-wrist-carry-servo",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
