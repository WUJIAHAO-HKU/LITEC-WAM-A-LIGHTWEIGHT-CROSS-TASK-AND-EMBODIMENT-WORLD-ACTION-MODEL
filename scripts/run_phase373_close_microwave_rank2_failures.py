#!/usr/bin/env python3
"""Test the third retrieved close-microwave route on the two heldout failures."""

from __future__ import annotations

import run_phase238_champion5_trainheldout as base


base.OUT = base.ROOT / "results/phase373_rlbench_close_microwave_rank2_failures"
base.TASKS = ("close_microwave",)
base.SEEDS = (730082, 730084)
base.PARALLEL = 2
base.PORT_BASE = 19320
base.DISPLAY_BASE = 2450
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", "2"]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
