#!/usr/bin/env python3
"""Start Phase557 only if the preceding slide gate did not accept a variant."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PREVIOUS_PID = 42925
CONFIRMATION = ROOT / "results/phase556_rlbench_slide_grasp_heldout/confirmation.json"
SCRIPT = ROOT / "scripts/run_phase557_558_slide_combined_gate.py"
LOG = ROOT / "results/phase557_rlbench_slide_combined_calibration/watcher.log"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    while alive(PREVIOUS_PID):
        time.sleep(15)
    if CONFIRMATION.exists():
        result = json.loads(CONFIRMATION.read_text())
        if result.get("accepted"):
            print("Phase557 skipped: Phase556 already accepted a slide variant", flush=True)
            return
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
