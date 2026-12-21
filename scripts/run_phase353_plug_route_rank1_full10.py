#!/usr/bin/env python3
"""Evaluate the plug-specific second-ranked train route on all heldout seeds."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase353_rlbench_plug_route_rank1_full10"
base.PARALLEL = 5
base.PORT_BASE = 19140
base.DISPLAY_BASE = 2290
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-plug-route-rank", "1"
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
