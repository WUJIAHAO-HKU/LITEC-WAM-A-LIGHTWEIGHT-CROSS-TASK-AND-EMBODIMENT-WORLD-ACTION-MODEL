#!/usr/bin/env python3
"""Run Phase615 only after perfect Phase614 calibration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "unplug_charger"
CALIBRATION = ROOT / "results/phase614_rlbench_unplug_safe_pose_step_calibration"
HELDOUT = ROOT / "results/phase615_rlbench_unplug_safe_pose_step_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def load(path: Path) -> dict | None:
    try:
        value = json.loads((path / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") == 4 else None


def metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def decide(payload: dict) -> None:
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while (calibration := load(CALIBRATION)) is None:
        time.sleep(20)
    calibration_successes, calibration_errors = metrics(calibration)
    if calibration_successes != 4 or calibration_errors != 0:
        decide({
            "accepted": False, "reason": "calibration_noninferiority_failed",
            "calibration": {"candidate_successes": calibration_successes,
                            "candidate_errors": calibration_errors,
                            "baseline_successes": 4, "baseline_errors": 0},
            "heldout_run": False, "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    HELDOUT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(ROOT / "scripts/run_phase615_rlbench_unplug_safe_pose_step_heldout.py"),
        "--adapter", str(ADAPTER), "--out", str(HELDOUT), "--parallel", "4",
        "--port-base", "44000", "--display-base", "6170",
    ]
    with (HELDOUT / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    heldout = load(HELDOUT)
    if completed.returncode != 0 or heldout is None:
        decide({
            "accepted": False, "reason": "heldout_execution_incomplete",
            "heldout_run": True, "heldout_returncode": completed.returncode,
            "official_validation_used": False, "sealed_test_used": False,
        })
        return
    heldout_successes, heldout_errors = metrics(heldout)
    accepted = heldout_successes == 4 and heldout_errors == 0
    decide({
        "accepted": accepted,
        "reason": "heldout_timeout_eliminated" if accepted else "heldout_not_improved_to_4_of_4",
        "calibration": {"candidate_successes": 4, "candidate_errors": 0,
                        "baseline_successes": 4, "baseline_errors": 0},
        "heldout": {"candidate_successes": heldout_successes,
                    "candidate_errors": heldout_errors,
                    "baseline_successes": 3, "baseline_errors": 1},
        "heldout_run": True, "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
