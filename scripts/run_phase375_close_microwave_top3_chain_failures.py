#!/usr/bin/env python3
"""Test observation-safe top-3 fallback on the two close-microwave failures."""

from __future__ import annotations

import run_phase238_champion5_trainheldout as base


base.OUT = base.ROOT / "results/phase375_rlbench_close_microwave_top3_chain_failures"
base.TASKS = ("close_microwave",)
base.SEEDS = (730082, 730084)
base.PARALLEL = 2
base.PORT_BASE = 19340
base.DISPLAY_BASE = 2470
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "3",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
