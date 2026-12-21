#!/usr/bin/env python3
"""Ten-seed train-heldout screen of the observable rank-0/1/2 body gate."""

from __future__ import annotations

import run_phase482_put_body_sparse_gate_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase485_rlbench_put_body_sparse_gate3_trainheldout10"
runner.PORT_BASE = 20780
runner.DISPLAY_BASE = 3880
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-put-body-rank2-axis-threshold", "0.01",
        "--trajectory-route-put-body-rank2-translation-threshold", "0.06",
    ]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
