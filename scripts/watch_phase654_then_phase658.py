#!/usr/bin/env python3
"""Serialize the corrected ToiletSeatUp gate before the SlideCabinet gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OLD_TOILET_WATCHER_PID = 34165
TOILET_DECISION = (
    ROOT / "results/phase654_rlbench_toilet_up_point_route_selection/decision.json"
)


def wait_for_old_watcher() -> None:
    while Path(f"/proc/{OLD_TOILET_WATCHER_PID}").exists():
        time.sleep(10)


def decision_accepted() -> bool:
    try:
        return bool(json.loads(TOILET_DECISION.read_text()).get("accepted", False))
    except (OSError, json.JSONDecodeError):
        return False


def archive_old_decision() -> None:
    if not TOILET_DECISION.exists():
        return
    target = TOILET_DECISION.with_name("decision.pre_resample.json")
    suffix = 1
    while target.exists():
        target = TOILET_DECISION.with_name(f"decision.pre_resample_{suffix}.json")
        suffix += 1
    os.replace(TOILET_DECISION, target)


def run(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-u", str(ROOT / "scripts" / script)],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"{script} failed with return code {result.returncode}")


def main() -> None:
    wait_for_old_watcher()
    if not decision_accepted():
        archive_old_decision()
        run("watch_phase653_launch_phase654.py")
    run("watch_phase657_launch_phase658.py")


if __name__ == "__main__":
    main()
