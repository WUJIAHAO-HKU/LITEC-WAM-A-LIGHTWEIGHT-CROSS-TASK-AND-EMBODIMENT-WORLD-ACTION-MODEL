#!/usr/bin/env python3
"""Test top-5 closed-loop fallback on both close-microwave failures."""

from __future__ import annotations

import run_phase375_close_microwave_top3_chain_failures as trial


trial.base.OUT = trial.base.ROOT / "results/phase381_rlbench_close_microwave_top5_chain_failures"
trial.base.PORT_BASE = 19380
trial.base.DISPLAY_BASE = 2510


def policy_command(task: str, port: int) -> list[str]:
    return trial._base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "5",
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
