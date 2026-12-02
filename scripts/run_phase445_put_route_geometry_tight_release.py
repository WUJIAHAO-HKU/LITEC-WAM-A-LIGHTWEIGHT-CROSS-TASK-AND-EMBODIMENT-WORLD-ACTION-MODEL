#!/usr/bin/env python3
"""PutUmbrella route geometry, 12 mm insertion, and 1 mm release gate."""

from __future__ import annotations

import run_phase444_put_route_geometry_depth12 as base


base.base.base.base.OUT = (
    base.base.base.base.ROOT
    / "results/phase445_rlbench_put_route_geometry_tight_release"
)
base.base.base.base.PORT_BASE = 19980
base.base.base.base.DISPLAY_BASE = 2980
parent_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-release-position-tolerance", "0.001",
    ]


base.base.base.base.policy_command = policy_command


if __name__ == "__main__":
    base.base.base.base.main()
