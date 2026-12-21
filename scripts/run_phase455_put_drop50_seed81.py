#!/usr/bin/env python3
"""Seed81 object-debug gravity drop 50 mm above train release plane."""

from __future__ import annotations

import run_phase453_put_direct_tip_train_height_xygate_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase455_rlbench_put_drop50_seed81"
debug.PORT_BASE = 20180
debug.DISPLAY_BASE = 3180
parent_policy_command = debug.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-release-drop-height", "0.050",
    ]


debug.policy_command = policy_command


if __name__ == "__main__":
    debug.main()
