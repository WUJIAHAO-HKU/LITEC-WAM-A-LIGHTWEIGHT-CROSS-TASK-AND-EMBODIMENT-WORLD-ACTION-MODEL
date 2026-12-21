#!/usr/bin/env python3
"""Advance Phase577 only after a strict calibration improvement."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CALIBRATION = ROOT / "results/phase577_rlbench_put_observation_closed_loop_calibration"
HELDOUT = ROOT / "results/phase578_rlbench_put_observation_closed_loop_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
TASK = "put_umbrella_in_umbrella_stand"


def load_summary(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") == 4 else None


def successes(summary: dict) -> int:
    return int(summary["per_task"][TASK]["successes"])


def write_decision(payload: dict) -> None:
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while (calibration := load_summary(CALIBRATION / "summary.json")) is None:
        time.sleep(20)
    calibration_successes = successes(calibration)
    if calibration_successes <= 0:
        write_decision({
            "accepted": False,
            "reason": "no_strict_calibration_improvement",
            "calibration": {"candidate": calibration_successes, "baseline": 0},
            "heldout_run": False,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return

    HELDOUT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE577_SPLIT"] = "heldout"
    command = [
        sys.executable, "-u",
        str(ROOT / "scripts/run_phase577_rlbench_put_observation_closed_loop_gate.py"),
        "--adapter", str(ADAPTER),
        "--out", str(HELDOUT),
        "--parallel", "4",
        "--port-base", "33300",
        "--display-base", "5830",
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
            "calibration": {"candidate": calibration_successes, "baseline": 0},
            "heldout_run": True,
            "heldout_returncode": completed.returncode,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    heldout_successes = successes(heldout)
    accepted = heldout_successes > 0
    write_decision({
        "accepted": accepted,
        "reason": (
            "strictly_improved_on_both_development_halves"
            if accepted else "no_strict_heldout_improvement"
        ),
        "calibration": {"candidate": calibration_successes, "baseline": 0},
        "heldout": {"candidate": heldout_successes, "baseline": 0},
        "heldout_run": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
