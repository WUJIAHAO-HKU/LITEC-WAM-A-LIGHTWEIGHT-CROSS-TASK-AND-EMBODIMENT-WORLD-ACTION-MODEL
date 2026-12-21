#!/usr/bin/env python3
"""Start Phase555 after both current PlugCharger gates release resources."""

from __future__ import annotations

import os
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = "/root/miniconda3/envs/libero/bin/python"
WAIT_PIDS = (62240, 3320)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


while any(alive(pid) for pid in WAIT_PIDS):
    time.sleep(30)

os.chdir(ROOT)
os.execv(
    PYTHON,
    [PYTHON, "-u", str(ROOT / "scripts/run_phase555_556_slide_grasp_gate.py")],
)
