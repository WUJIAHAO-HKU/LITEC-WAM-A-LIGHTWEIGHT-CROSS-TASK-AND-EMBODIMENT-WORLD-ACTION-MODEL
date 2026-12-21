#!/usr/bin/env python3
"""Smoke test route54 detection with train episode13 world grasp geometry."""

from __future__ import annotations

import run_phase377_slide_sparse_rank2_chain_full10 as champion


champion.trial.base.OUT = (
    champion.trial.base.ROOT / "results/phase438_rlbench_slide_seed88_route13_grasp"
)
champion.trial.base.SEEDS = (730088,)
champion.trial.base.PARALLEL = 1
champion.trial.base.PORT_BASE = 19779
champion.trial.base.DISPLAY_BASE = 2919
base_policy_command = champion.trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-slide-broad-handle-route-indices",
        "54",
        "--trajectory-route-slide-broad-handle-grasp-reference-index",
        "13",
        "--trajectory-route-alternate-after",
        "0",
        "--trajectory-route-max-candidates",
        "1",
    ]


champion.trial.base.policy_command = policy_command


if __name__ == "__main__":
    champion.trial.base.main()
