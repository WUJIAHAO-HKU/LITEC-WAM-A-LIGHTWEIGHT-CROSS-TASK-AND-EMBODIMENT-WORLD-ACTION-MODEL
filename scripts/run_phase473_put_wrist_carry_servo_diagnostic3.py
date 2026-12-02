#!/usr/bin/env python3
"""Three-seed wrist-RGB-D whole-carry servo diagnostic screen."""

from __future__ import annotations

import run_phase472_put_pose_diagnostic as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase473_rlbench_put_wrist_carry_servo_diagnostic3"
runner.PORT_BASE = 20500
runner.DISPLAY_BASE = 3600
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-wrist-carry-servo",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
