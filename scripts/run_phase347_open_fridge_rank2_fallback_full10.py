#!/usr/bin/env python3
"""Evaluate observation-triggered OpenFridge rank-2 fallback on all heldout seeds."""

from __future__ import annotations

import run_phase271_open_fridge_v3_crossseed10 as base


base.OUT = base.ROOT / "results/phase347_rlbench_open_fridge_rank2_fallback_full10"
base.PARALLEL = 5
base.PORT_BASE = 19080
base.DISPLAY_BASE = 2230
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-open-fridge-stage-recovery",
        "--trajectory-route-open-fridge-rank2-fallback",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
