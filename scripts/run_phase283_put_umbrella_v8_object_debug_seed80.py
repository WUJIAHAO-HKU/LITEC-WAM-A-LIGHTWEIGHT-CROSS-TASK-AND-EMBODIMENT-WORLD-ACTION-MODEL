#!/usr/bin/env python3
"""Diagnostic entity trace for PutUmbrella attachment retry v8."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase269_put_umbrella_grasp_alignment_debug_seed80 as base  # noqa: E402


base.OUT = ROOT / "results/phase283_rlbench_put_umbrella_v8_object_debug_seed80"
base.PORT_BASE = 18290
base.DISPLAY_BASE = 1585

_base_policy_command = base.policy_command
_base_evaluation_shell = base.evaluation_shell


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815",
        "-0.028306",
        "-0.073352",
    ]
    return command


def evaluation_shell(task: str, port: int, display: int, shard: Path) -> str:
    return _base_evaluation_shell(task, port, display, shard).replace(
        "--max-steps 120", "--max-steps 300"
    )


base.policy_command = policy_command
base.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    base.main()
