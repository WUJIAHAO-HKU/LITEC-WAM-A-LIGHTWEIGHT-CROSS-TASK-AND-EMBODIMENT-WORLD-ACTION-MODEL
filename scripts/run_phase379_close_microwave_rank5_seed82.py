#!/usr/bin/env python3
"""Test the sixth retrieved close-microwave route on heldout seed82."""

from __future__ import annotations

import run_phase378_close_microwave_rank4_seed82 as trial


trial.trial.base.OUT = trial.trial.base.ROOT / "results/phase379_rlbench_close_microwave_rank5_seed82"
trial.trial.base.PORT_BASE = 19371
trial.trial.base.DISPLAY_BASE = 2501


def policy_command(task: str, port: int) -> list[str]:
    return trial.trial._base_policy_command(task, port) + ["--trajectory-route-rank", "5"]


trial.trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.trial.base.main()
