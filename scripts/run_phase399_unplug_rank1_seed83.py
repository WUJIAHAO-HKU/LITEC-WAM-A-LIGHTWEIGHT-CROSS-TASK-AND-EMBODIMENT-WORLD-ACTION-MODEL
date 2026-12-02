#!/usr/bin/env python3
"""Test rank-1 UnplugCharger routing on the infrastructure-hard seed83."""

from __future__ import annotations

import run_phase252_unplug_v3_trainheldout as base


RANK = 1
base.OUT = base.ROOT / "results/phase399_rlbench_unplug_rank1_seed83"
base.SEEDS = (730083,)
base.PARALLEL = 1
base.PORT_BASE = 19470
base.DISPLAY_BASE = 2600
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + ["--trajectory-route-rank", str(RANK)]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
