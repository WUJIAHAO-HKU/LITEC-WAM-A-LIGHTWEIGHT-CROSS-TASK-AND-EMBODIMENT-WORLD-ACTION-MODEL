#!/usr/bin/env python3
"""Launch the low-memory toilet rank gate after all slide work has ended."""

from __future__ import annotations

import os
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
WAIT_PIDS = (61008, 22151)
SCRIPT = ROOT / "scripts/run_phase560_561_toilet_up_rank_gate.py"
LOG = ROOT / "results/phase560_rlbench_toilet_up_rank_calibration/watcher.log"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    while any(alive(pid) for pid in WAIT_PIDS):
        time.sleep(15)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(descriptor, 1)
    os.dup2(descriptor, 2)
    if descriptor > 2:
        os.close(descriptor)
    os.execv("/root/miniconda3/envs/libero/bin/python", [
        "/root/miniconda3/envs/libero/bin/python", "-u", str(SCRIPT)
    ])


if __name__ == "__main__":
    main()
