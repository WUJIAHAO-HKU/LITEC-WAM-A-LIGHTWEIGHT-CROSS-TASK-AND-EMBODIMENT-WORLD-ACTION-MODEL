#!/usr/bin/env python3
"""One isolated PutUmbrella XY-compensation grid worker for seed 730080."""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase295_put_umbrella_v13_object_debug_seed80 as v13  # noqa: E402


label = os.environ["EIWAM_GRID_LABEL"]
compensation = tuple(
    float(os.environ[name])
    for name in ("EIWAM_COMP_X", "EIWAM_COMP_Y", "EIWAM_COMP_Z")
)
v13.base.OUT = ROOT / "results/phase304_rlbench_put_xy_grid_seed80" / label
v13.base.PORT_BASE = int(os.environ["EIWAM_GRID_PORT"])
v13.base.DISPLAY_BASE = int(os.environ["EIWAM_GRID_DISPLAY"])
_base_policy_command = v13._base_policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _base_policy_command(task, port)
    command += [
        "--trajectory-route-put-grasp-transform-compensation",
        *(f"{value:.6f}" for value in compensation),
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-height-only",
    ]
    return command


v13.base.policy_command = policy_command


if __name__ == "__main__":
    v13.base.main()
