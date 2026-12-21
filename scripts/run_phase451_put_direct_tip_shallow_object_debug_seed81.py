#!/usr/bin/env python3
"""Object-debug test of direct-tip XY with zero extra insertion depth."""

from __future__ import annotations

import run_phase450_put_direct_tip_object_debug_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase451_rlbench_put_direct_tip_shallow_object_debug_seed81"
debug.PORT_BASE = 20100
debug.DISPLAY_BASE = 3100
parent_policy_command = debug.policy_command
parent_evaluation_shell = debug.evaluation_shell


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-visual-insertion-depth", "0.0",
    ]


def evaluation_shell(task: str, port: int, display: int, shard):
    return parent_evaluation_shell(task, port, display, shard).replace(
        "--max-steps 400", "--max-steps 220"
    )


debug.policy_command = policy_command
debug.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    debug.main()
