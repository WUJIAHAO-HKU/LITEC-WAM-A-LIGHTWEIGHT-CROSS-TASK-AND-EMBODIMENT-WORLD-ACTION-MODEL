#!/usr/bin/env python3
"""Launch train-only ToiletSeatUp progress training after Phase626 exits."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SUMMARY = ROOT / "results/phase626_rlbench_strict_composite_v8/summary.json"
SELECTED = ROOT / "results/phase637_rlbench_toilet_up_observation_progress/selected/summary.json"
DEPLOYED_RUNTIME = ROOT / "scripts/run_eiwam_rlbench.py"
DEPLOYED_MARKER = "--trajectory-route-put-release-settled-pose-fallback-route-indices"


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
    # The Phase628 watcher deploys the tested runtime immediately after the
    # Phase626 parent exits.  Do not import project modules while that copy and
    # its regression suite are still in flight.
    while DEPLOYED_MARKER not in DEPLOYED_RUNTIME.read_text():
        time.sleep(5)
    if SELECTED.is_file():
        return
    out = ROOT / "results/phase637_rlbench_toilet_up_observation_progress"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(
            ["bash", str(ROOT / "scripts/launch_phase637_rlbench_toilet_up_observation_progress.sh")],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    (out / "launcher.returncode").write_text(f"{completed.returncode}\n")


if __name__ == "__main__":
    main()
