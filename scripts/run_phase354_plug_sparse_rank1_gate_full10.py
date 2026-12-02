#!/usr/bin/env python3
"""Evaluate the train-heldout-tuned sparse plug rank-1 gate on all seeds."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase354_rlbench_plug_sparse_rank1_gate_full10"
base.PARALLEL = 5
base.PORT_BASE = 19150
base.DISPLAY_BASE = 2300
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-plug-low-distance-rank1-threshold", "0.35"
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
