#!/usr/bin/env python3
"""Smoke test route-54 frozen wrist plus contact-only 1 cm pull steps."""

from __future__ import annotations

import run_phase377_slide_sparse_rank2_chain_full10 as champion


champion.trial.base.OUT = (
    champion.trial.base.ROOT / "results/phase433_rlbench_slide_seed88_locked_small_pull"
)
champion.trial.base.SEEDS = (730088,)
champion.trial.base.PARALLEL = 1
champion.trial.base.PORT_BASE = 19774
champion.trial.base.DISPLAY_BASE = 2914
base_policy_command = champion.trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-slide-pull-position-only-route-indices",
        "54",
        "--trajectory-route-slide-pull-max-step",
        "0.01",
    ]


champion.trial.base.policy_command = policy_command


if __name__ == "__main__":
    champion.trial.base.main()
