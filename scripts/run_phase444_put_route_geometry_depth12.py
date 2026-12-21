#!/usr/bin/env python3
"""PutUmbrella route-specific handle geometry with 12 mm insertion depth."""

from __future__ import annotations

import run_phase443_put_full_visual_depth12 as base


base.base.base.OUT = base.base.base.ROOT / "results/phase444_rlbench_put_route_geometry_depth12"
base.base.base.PORT_BASE = 19960
base.base.base.DISPLAY_BASE = 2960
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-release-route-handle-geometry",
    ]


base.base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.base.main()
