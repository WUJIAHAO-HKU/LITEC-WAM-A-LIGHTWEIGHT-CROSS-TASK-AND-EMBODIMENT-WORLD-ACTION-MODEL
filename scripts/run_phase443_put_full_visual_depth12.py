#!/usr/bin/env python3
"""PutUmbrella full RGB-D alignment with 12 mm observed insertion depth."""

from __future__ import annotations

import run_phase442_put_full_visual_current as base


base.base.OUT = base.base.ROOT / "results/phase443_rlbench_put_full_visual_depth12"
base.base.PORT_BASE = 19940
base.base.DISPLAY_BASE = 2940
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-visual-insertion-depth", "0.012",
    ]


base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.main()
