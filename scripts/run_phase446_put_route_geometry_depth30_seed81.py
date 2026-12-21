#!/usr/bin/env python3
"""Seed81 depth diagnostic: route geometry, 30 mm insertion, 1 mm gate."""

from __future__ import annotations

import run_phase445_put_route_geometry_tight_release as base


runner = base.base.base.base.base
runner.OUT = runner.ROOT / "results/phase446_rlbench_put_route_geometry_depth30_seed81"
runner.SEEDS = (730081,)
runner.PARALLEL = 1
runner.PORT_BASE = 20000
runner.DISPLAY_BASE = 3000
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-visual-insertion-depth", "0.030",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
