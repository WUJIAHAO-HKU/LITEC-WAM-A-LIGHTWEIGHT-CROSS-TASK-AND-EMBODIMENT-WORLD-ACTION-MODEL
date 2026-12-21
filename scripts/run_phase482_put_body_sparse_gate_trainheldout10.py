#!/usr/bin/env python3
"""Ten-seed train-heldout screen of the observable rank0/rank1 body gate."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase482_rlbench_put_body_sparse_gate_trainheldout10"
runner.PORT_BASE = 20700
runner.DISPLAY_BASE = 3800
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-body-rank1-translation-threshold", "0.06",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
