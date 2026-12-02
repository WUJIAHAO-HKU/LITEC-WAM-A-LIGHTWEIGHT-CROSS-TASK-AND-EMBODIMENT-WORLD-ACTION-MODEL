#!/usr/bin/env python3
"""Evaluate the bounded top-3 ToiletSeatUp route chain on all heldout seeds."""

from __future__ import annotations

import run_phase245_champion6_trainheldout as base


base.OUT = base.ROOT / "results/phase360_rlbench_toilet_up_rank2_chain_full10"
base.TASKS = ("toilet_seat_up",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 19210
base.DISPLAY_BASE = 2360
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "3",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
