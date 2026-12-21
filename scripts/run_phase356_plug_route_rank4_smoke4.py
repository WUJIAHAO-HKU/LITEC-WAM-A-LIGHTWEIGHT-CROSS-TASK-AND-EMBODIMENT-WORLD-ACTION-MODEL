#!/usr/bin/env python3
"""Test plug-specific fifth-ranked train route on four fixed failures."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase356_rlbench_plug_route_rank4_smoke4"
base.SEEDS = (730080, 730082, 730084, 730085)
base.PARALLEL = 4
base.PORT_BASE = 19170
base.DISPLAY_BASE = 2320
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-plug-route-rank", "4"
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
