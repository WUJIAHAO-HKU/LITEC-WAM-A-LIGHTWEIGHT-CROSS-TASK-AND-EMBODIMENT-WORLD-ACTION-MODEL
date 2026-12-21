#!/usr/bin/env python3
"""Test the third-ranked train-only plug route on three fixed failures."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase350_rlbench_plug_rank2_smoke3"
base.SEEDS = (730084, 730085, 730086)
base.PARALLEL = 3
base.PORT_BASE = 19110
base.DISPLAY_BASE = 2260
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", "2"]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
