#!/usr/bin/env python3
"""Strict train-heldout smoke test for PutUmbrella v5 compensation."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase266_put_umbrella_v4_seed80 as base  # noqa: E402


base.OUT = ROOT / "results/phase272_rlbench_put_umbrella_v5_seed80"
base.PORT_BASE = 18170
base.DISPLAY_BASE = 1560

_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-umbrella-grasp-alignment",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815",
        "-0.028306",
        "-0.073352",
    ]
    return command


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
