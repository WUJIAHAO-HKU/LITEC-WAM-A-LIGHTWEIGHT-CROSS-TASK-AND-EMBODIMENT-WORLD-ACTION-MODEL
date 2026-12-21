#!/usr/bin/env python3
"""Evaluate low-distance rank-3 UnplugCharger gate on all heldout seeds."""

from __future__ import annotations

import run_phase252_unplug_v3_trainheldout as base


base.OUT = base.ROOT / "results/phase404_rlbench_unplug_sparse_rank3_gate_full10"
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 5
base.PORT_BASE = 19490
base.DISPLAY_BASE = 2620
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-unplug-low-distance-rank3-threshold", "0.31",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
