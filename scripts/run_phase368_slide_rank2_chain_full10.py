#!/usr/bin/env python3
"""Evaluate re-aligned top-3 SlideCabinet route chaining on all heldout seeds."""

from __future__ import annotations

import run_phase263_slide_global_fallback_hard5 as base


base.OUT = base.ROOT / "results/phase368_rlbench_slide_rank2_chain_full10"
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 19260
base.DISPLAY_BASE = 2410
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "3",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
