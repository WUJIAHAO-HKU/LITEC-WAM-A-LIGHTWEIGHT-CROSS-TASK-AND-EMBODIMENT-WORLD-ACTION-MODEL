#!/usr/bin/env python3
"""Test the second-ranked train-only plug route on three fixed failures."""

from __future__ import annotations

from run_phase294_plug_insertion_search_v3_full10 import base


base.OUT = base.ROOT / "results/phase349_rlbench_plug_rank1_smoke3"
base.SEEDS = (730084, 730085, 730086)
base.PARALLEL = 3
base.PORT_BASE = 19100
base.DISPLAY_BASE = 2250
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", "1"]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
