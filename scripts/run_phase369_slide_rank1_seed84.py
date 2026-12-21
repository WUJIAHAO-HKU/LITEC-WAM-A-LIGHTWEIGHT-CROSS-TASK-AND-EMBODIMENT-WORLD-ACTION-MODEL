#!/usr/bin/env python3
"""Test an alternate SlideCabinet route that avoids seed84's bad plan."""

from __future__ import annotations

import run_phase263_slide_global_fallback_hard5 as base


RANK = 1
base.OUT = base.ROOT / "results/phase369_rlbench_slide_rank1_seed84"
base.SEEDS = (730084,)
base.PARALLEL = 1
base.PORT_BASE = 19270
base.DISPLAY_BASE = 2420
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-rank", str(RANK)
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
