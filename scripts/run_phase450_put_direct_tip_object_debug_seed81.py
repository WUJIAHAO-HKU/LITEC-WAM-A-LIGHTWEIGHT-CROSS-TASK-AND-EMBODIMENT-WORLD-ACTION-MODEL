#!/usr/bin/env python3
"""Diagnosis-only object trace for the seed81 direct-tip policy."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase269_put_umbrella_grasp_alignment_debug_seed80 as debug  # noqa: E402
import run_phase449_put_direct_tip_seed81 as policy  # noqa: E402


debug.OUT = ROOT / "results/phase450_rlbench_put_direct_tip_object_debug_seed81"
debug.SEED = 730081
debug.PORT_BASE = 20080
debug.DISPLAY_BASE = 3080
debug.policy_command = policy.policy_command
parent_evaluation_shell = debug.evaluation_shell


def evaluation_shell(task: str, port: int, display: int, shard: Path) -> str:
    return parent_evaluation_shell(task, port, display, shard).replace(
        "--max-steps 120", "--max-steps 400"
    )


debug.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    debug.main()
