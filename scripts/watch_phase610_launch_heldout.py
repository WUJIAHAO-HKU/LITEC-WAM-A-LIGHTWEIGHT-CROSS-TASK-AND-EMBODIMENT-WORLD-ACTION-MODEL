#!/usr/bin/env python3
"""Run OpenFridge held-out only after strict Phase610 calibration gain."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "open_fridge"
CALIBRATION = ROOT / "results/phase610_rlbench_open_fridge_directional_wam_residual_calibration"
HELDOUT = ROOT / "results/phase611_rlbench_open_fridge_directional_wam_residual_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def load(path: Path) -> dict | None:
    try:
        value = json.loads((path / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") == 4 else None


def score(summary: dict) -> int:
    return int(summary["per_task"][TASK]["successes"])


def decide(payload: dict) -> None:
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while (calibration := load(CALIBRATION)) is None:
        time.sleep(20)
    calibration_score = score(calibration)
    if calibration_score <= 1:
        decide({
            "accepted": False,
            "reason": "no_strict_calibration_improvement",
            "calibration": {"candidate": calibration_score, "baseline": 1},
            "heldout_run": False,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    HELDOUT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(ROOT / "scripts/run_phase611_rlbench_open_fridge_directional_wam_residual_heldout.py"),
        "--adapter", str(ADAPTER), "--out", str(HELDOUT), "--parallel", "4",
        "--port-base", "43600", "--display-base", "6130",
    ]
    with (HELDOUT / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    heldout = load(HELDOUT)
    if completed.returncode != 0 or heldout is None:
        decide({
            "accepted": False, "reason": "heldout_execution_incomplete",
            "calibration": {"candidate": calibration_score, "baseline": 1},
            "heldout_run": True, "heldout_returncode": completed.returncode,
            "official_validation_used": False, "sealed_test_used": False,
        })
        return
    heldout_score = score(heldout)
    accepted = heldout_score >= 2
    decide({
        "accepted": accepted,
        "reason": (
            "strict_calibration_improvement_without_heldout_regression"
            if accepted else "heldout_regression"
        ),
        "calibration": {"candidate": calibration_score, "baseline": 1},
        "heldout": {"candidate": heldout_score, "baseline": 2},
        "heldout_run": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
