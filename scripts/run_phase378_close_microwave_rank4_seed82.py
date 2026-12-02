#!/usr/bin/env python3
"""Test the fifth retrieved close-microwave route on heldout seed82."""

from __future__ import annotations

import run_phase373_close_microwave_rank2_failures as trial


trial.base.OUT = trial.base.ROOT / "results/phase378_rlbench_close_microwave_rank4_seed82"
trial.base.SEEDS = (730082,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = 19370
trial.base.DISPLAY_BASE = 2500


def policy_command(task: str, port: int) -> list[str]:
    return trial._base_policy_command(task, port) + ["--trajectory-route-rank", "4"]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
