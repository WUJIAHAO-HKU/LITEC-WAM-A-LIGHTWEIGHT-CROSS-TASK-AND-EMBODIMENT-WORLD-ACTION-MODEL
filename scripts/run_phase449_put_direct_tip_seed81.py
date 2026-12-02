#!/usr/bin/env python3
"""Seed81 direct endpoint-to-stand alignment with robust train-only gating."""

from __future__ import annotations

import run_phase448_put_carry_tip_priority_seed81 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase449_rlbench_put_direct_tip_seed81"
runner.PORT_BASE = 20060
runner.DISPLAY_BASE = 3060
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-direct-tip-alignment",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
