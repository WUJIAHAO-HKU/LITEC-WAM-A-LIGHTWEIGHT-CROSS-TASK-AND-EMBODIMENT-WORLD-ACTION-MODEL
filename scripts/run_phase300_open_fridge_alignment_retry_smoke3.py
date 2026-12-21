#!/usr/bin/env python3
"""Evaluate one-shot OpenFridge RGB-D realignment on seeds 81, 82, and 88."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase300_rlbench_open_fridge_alignment_retry_smoke3"
base.SEEDS = (730081, 730082, 730088)
base.PARALLEL = 3
base.PORT_BASE = 18560
base.DISPLAY_BASE = 1780
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    if task == "open_fridge":
        command += ["--trajectory-route-open-fridge-stage-recovery"]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
