#!/usr/bin/env python3
"""Deploy tested Put reliability code only after Phase626 fully exits."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
STAGING = Path("/tmp/eiwam_phase628_staging_20260906")
SUMMARY = ROOT / "results/phase626_rlbench_strict_composite_v8/summary.json"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT = ROOT / "results/phase628_rlbench_put_route28_settled_calibration"


def phase626_running() -> bool:
    marker = b"run_phase626_rlbench_strict_composite_v8.py"
    own_pid = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            if marker in (entry / "cmdline").read_bytes():
                return True
        except OSError:
            continue
    return False


def main() -> None:
    while not SUMMARY.is_file():
        time.sleep(30)
    while phase626_running():
        time.sleep(10)
    files = (
        ("src/sparseroute_wam/models/rlbench_trajectory_route.py",
         "src/sparseroute_wam/models/rlbench_trajectory_route.py"),
        ("scripts/run_eiwam_rlbench.py", "scripts/run_eiwam_rlbench.py"),
        ("tests/test_rlbench_trajectory_route.py", "tests/test_rlbench_trajectory_route.py"),
        ("scripts/run_phase628_rlbench_put_route28_settled_calibration.py",
         "scripts/run_phase628_rlbench_put_route28_settled_calibration.py"),
        ("scripts/run_phase629_rlbench_put_route28_settled_heldout.py",
         "scripts/run_phase629_rlbench_put_route28_settled_heldout.py"),
        ("scripts/watch_phase628_launch_heldout.py",
         "scripts/watch_phase628_launch_heldout.py"),
        ("scripts/run_phase630_rlbench_strict_composite_v9.py",
         "scripts/run_phase630_rlbench_strict_composite_v9.py"),
        ("scripts/watch_phase628_launch_phase630.py",
         "scripts/watch_phase628_launch_phase630.py"),
    )
    for source, destination in files:
        shutil.copy2(STAGING / source, ROOT / destination)
    check = subprocess.run(
        [sys.executable, "-m", "pytest", "-q",
         "tests/test_rlbench_runtime_recovery.py",
         "tests/test_rlbench_isolated_wam.py",
         "tests/test_rlbench_trajectory_route.py"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}"},
        check=False,
    )
    if check.returncode != 0:
        raise SystemExit(check.returncode)
    if (OUT / "summary.json").is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "results/phase628.launch.log").open("ab", buffering=0) as log:
        subprocess.Popen(
            [sys.executable, "-u",
             str(ROOT / "scripts/run_phase628_rlbench_put_route28_settled_calibration.py"),
             "--adapter", str(ADAPTER), "--out", str(OUT), "--parallel", "4",
             "--port-base", "45200", "--display-base", "6290"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
    for script, log_name in (
        ("watch_phase628_launch_heldout.py", "phase628.watcher.log"),
        ("watch_phase628_launch_phase630.py", "phase628.phase630-watcher.log"),
    ):
        with (ROOT / "results" / log_name).open("ab", buffering=0) as log:
            subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "scripts" / script)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )


if __name__ == "__main__":
    main()
