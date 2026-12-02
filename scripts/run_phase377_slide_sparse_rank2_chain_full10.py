#!/usr/bin/env python3
"""Evaluate sparse rank-2 start plus top-3 SlideCabinet recovery."""

from __future__ import annotations

import run_phase368_slide_rank2_chain_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase377_rlbench_slide_sparse_rank2_chain_full10"
trial.base.PORT_BASE = 19360
trial.base.DISPLAY_BASE = 2490
_chain_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _chain_policy_command(task, port) + [
        "--trajectory-route-slide-low-distance-rank2-threshold", "0.008",
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
