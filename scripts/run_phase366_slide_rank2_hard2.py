#!/usr/bin/env python3
"""Test third-ranked slide routes on the two unresolved valid failures."""

from __future__ import annotations

import run_phase263_slide_global_fallback_hard5 as base


base.OUT = base.ROOT / "results/phase366_rlbench_slide_rank2_hard2"
base.SEEDS = (730087, 730088)
base.PARALLEL = 2
base.PORT_BASE = 19240
base.DISPLAY_BASE = 2390
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", "2"]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
