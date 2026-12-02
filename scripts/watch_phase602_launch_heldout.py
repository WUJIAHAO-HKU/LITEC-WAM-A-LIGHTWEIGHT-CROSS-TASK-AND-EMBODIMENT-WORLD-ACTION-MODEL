#!/usr/bin/env python3
"""Advance CloseMicrowave terminal replay only after strict calibration gain."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CALIBRATION = ROOT / "results/phase602_rlbench_close_microwave_terminal_replay_calibration"
HELDOUT = ROOT / "results/phase603_rlbench_close_microwave_terminal_replay_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
TASK = "close_microwave"


def load_summary(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") == 4 else None


def score(summary: dict) -> int:
    return int(summary["per_task"][TASK]["successes"])


def write_decision(payload: dict) -> None:
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while (calibration := load_summary(CALIBRATION / "summary.json")) is None:
        time.sleep(20)
    calibration_score = score(calibration)
    if calibration_score <= 2:
        write_decision({
            "accepted": False,
            "reason": "no_strict_calibration_improvement",
            "calibration": {"candidate": calibration_score, "baseline": 2},
            "heldout_run": False,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    HELDOUT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE602_SPLIT"] = "heldout"
    command = [
        sys.executable, "-u",
        str(ROOT / "scripts/run_phase602_rlbench_close_microwave_terminal_replay_gate.py"),
        "--adapter", str(ADAPTER), "--out", str(HELDOUT), "--parallel", "4",
        "--port-base", "36510", "--display-base", "6030",
    ]
    with (HELDOUT / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, stdout=log,
            stderr=subprocess.STDOUT, check=False,
        )
    heldout = load_summary(HELDOUT / "summary.json")
    if completed.returncode != 0 or heldout is None:
        write_decision({
            "accepted": False,
            "reason": "heldout_execution_incomplete",
            "calibration": {"candidate": calibration_score, "baseline": 2},
            "heldout_run": True,
            "heldout_returncode": completed.returncode,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    heldout_score = score(heldout)
    accepted = heldout_score >= 3
    write_decision({
        "accepted": accepted,
        "reason": (
            "strict_total_improvement_without_heldout_regression"
            if accepted else "heldout_regression"
        ),
        "calibration": {"candidate": calibration_score, "baseline": 2},
        "heldout": {"candidate": heldout_score, "baseline": 3},
        "heldout_run": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
