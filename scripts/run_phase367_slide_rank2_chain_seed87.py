#!/usr/bin/env python3
"""Smoke-test a re-aligned top-3 SlideCabinet route chain on seed 87."""

from __future__ import annotations

import run_phase263_slide_global_fallback_hard5 as base


base.OUT = base.ROOT / "results/phase367_rlbench_slide_rank2_chain_seed87"
base.SEEDS = (730087,)
base.PARALLEL = 1
base.PORT_BASE = 19250
base.DISPLAY_BASE = 2400
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "3",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
