#!/usr/bin/env python3
"""Test a deeper PickAndLift route on the sole fixed failure."""

from __future__ import annotations

import run_phase245_champion6_trainheldout as base


RANK = 3
base.OUT = base.ROOT / "results/phase361_rlbench_pick_rank3_seed82"
base.TASKS = ("pick_and_lift",)
base.SEEDS = (730082,)
base.PARALLEL = 1
base.PORT_BASE = 19220
base.DISPLAY_BASE = 2370
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-rank", str(RANK)
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
