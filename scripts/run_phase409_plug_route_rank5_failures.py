#!/usr/bin/env python3
"""Test plug-specific rank-5 route on all seven heldout failures."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase409_rlbench_plug_route_rank5_failures"
base.SEEDS = (730080, 730082, 730084, 730085, 730087, 730088, 730089)
base.PARALLEL = 3
base.PORT_BASE = 19540
base.DISPLAY_BASE = 2670
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-plug-route-rank", "5"
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
