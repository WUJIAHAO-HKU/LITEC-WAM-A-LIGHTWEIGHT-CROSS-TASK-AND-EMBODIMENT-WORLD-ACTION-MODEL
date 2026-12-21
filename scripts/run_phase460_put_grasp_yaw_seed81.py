#!/usr/bin/env python3
"""Train-heldout seed81 test of visual grasp-yaw canonicalization."""

from __future__ import annotations

import run_phase453_put_direct_tip_train_height_xygate_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase460_rlbench_put_grasp_yaw_seed81"
debug.PORT_BASE = 20300
debug.DISPLAY_BASE = 3300
parent_policy_command = debug.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-grasp-yaw-alignment",
    ]


debug.policy_command = policy_command


if __name__ == "__main__":
    debug.main()
