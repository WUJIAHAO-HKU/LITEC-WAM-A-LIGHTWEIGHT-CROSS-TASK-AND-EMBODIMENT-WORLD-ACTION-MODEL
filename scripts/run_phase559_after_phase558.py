#!/usr/bin/env python3
"""Launch the MT15 integration run only after Phase558 accepts a slide route."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PREVIOUS_PID = 61008
CONFIRMATION = ROOT / "results/phase558_rlbench_slide_combined_heldout/confirmation.json"
SCRIPT = ROOT / "scripts/run_phase559_rlbench_strict_composite_v3.py"
OUT = ROOT / "results/phase559_rlbench_strict_composite_v3"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    while alive(PREVIOUS_PID):
        time.sleep(15)
    if not CONFIRMATION.exists():
        print("Phase559 skipped: Phase558 confirmation does not exist", flush=True)
        return
    result = json.loads(CONFIRMATION.read_text())
    if not result.get("accepted"):
        print("Phase559 skipped: Phase558 rejected the selected variant", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "driver.log"
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(descriptor, 1)
    os.dup2(descriptor, 2)
    if descriptor > 2:
        os.close(descriptor)
    os.execv("/root/miniconda3/envs/libero/bin/python", [
        "/root/miniconda3/envs/libero/bin/python", "-u", str(SCRIPT),
        "--adapter",
        str(ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"),
        "--out", str(OUT),
        "--parallel", "8",
        "--port-base", "47400",
        "--display-base", "8600",
    ])


if __name__ == "__main__":
    main()
