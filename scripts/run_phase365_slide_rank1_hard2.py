#!/usr/bin/env python3
"""Test second-ranked slide routes on the two unresolved valid failures."""

from __future__ import annotations

import run_phase263_slide_global_fallback_hard5 as base


base.OUT = base.ROOT / "results/phase365_rlbench_slide_rank1_hard2"
base.SEEDS = (730087, 730088)
base.PARALLEL = 2
base.PORT_BASE = 19230
base.DISPLAY_BASE = 2380
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", "1"]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
