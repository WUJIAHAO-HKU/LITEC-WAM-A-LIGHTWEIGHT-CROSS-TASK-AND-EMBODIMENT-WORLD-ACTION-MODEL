#!/usr/bin/env python3
"""Seed81 bounded XY-calibrated 30 mm gravity-drop diagnosis."""

from __future__ import annotations

import run_phase454_put_drop30_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase456_rlbench_put_drop30_xycal_seed81"
debug.PORT_BASE = 20200
debug.DISPLAY_BASE = 3200
parent_policy_command = debug.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-release-drop-xy-offset",
        "0.047595", "-0.025599",
    ]


debug.policy_command = policy_command


if __name__ == "__main__":
    debug.main()
