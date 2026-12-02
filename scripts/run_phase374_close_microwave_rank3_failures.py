#!/usr/bin/env python3
"""Test the fourth retrieved close-microwave route on the two heldout failures."""

from __future__ import annotations

import run_phase373_close_microwave_rank2_failures as trial


trial.base.OUT = trial.base.ROOT / "results/phase374_rlbench_close_microwave_rank3_failures"
trial.base.PORT_BASE = 19330
trial.base.DISPLAY_BASE = 2460


def policy_command(task: str, port: int) -> list[str]:
    return trial._base_policy_command(task, port) + ["--trajectory-route-rank", "3"]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
