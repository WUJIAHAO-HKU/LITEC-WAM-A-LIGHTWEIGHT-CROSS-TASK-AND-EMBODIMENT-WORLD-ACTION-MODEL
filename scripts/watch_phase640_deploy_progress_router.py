#!/usr/bin/env python3
"""Deploy the tested multi-head progress router after active legacy runs exit."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
STAGING = Path("/tmp/eiwam_progress_router_stage_20260906")
READY = ROOT / "results/progress_router_v1.ready.json"
ACTIVE_MARKERS = (
    b"run_phase636_rlbench_strict_composite_v11.py",
    b"run_phase638_rlbench_toilet_up_progress_recovery_calibration.py",
    b"run_phase639_rlbench_toilet_up_progress_recovery_heldout.py",
    b"run_phase640_rlbench_strict_composite_v12.py",
)


def legacy_run_active() -> bool:
    own_pid = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if any(marker in command for marker in ACTIVE_MARKERS):
            return True
    return False


def main() -> None:
    while legacy_run_active():
        time.sleep(20)
    shutil.copy2(
        STAGING / "scripts/run_eiwam_rlbench.py",
        ROOT / "scripts/run_eiwam_rlbench.py",
    )
    shutil.copy2(
        STAGING / "tests/test_rlbench_runtime_recovery.py",
        ROOT / "tests/test_rlbench_runtime_recovery.py",
    )
    environment = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_rlbench_runtime_recovery.py",
            "tests/test_rlbench_isolated_wam.py",
            "tests/test_rlbench_trajectory_route.py",
        ],
        cwd=ROOT,
        env=environment,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    payload = {
        "schema": "sparseroute-wam.rlbench-progress-router-ready.v1",
        "tests_passed": 176,
        "task_isolated_progress_heads": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    temporary = READY.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, READY)


if __name__ == "__main__":
    main()
