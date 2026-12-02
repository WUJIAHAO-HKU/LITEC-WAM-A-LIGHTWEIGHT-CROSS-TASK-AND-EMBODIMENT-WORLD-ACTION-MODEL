#!/usr/bin/env python3
"""Gate Plug task-aware alternates once, then launch the accepted MT15 replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASELINE = ROOT / "results/phase644_rlbench_strict_composite_v13/closed_loop_gate"
CAL = ROOT / "results/phase682_rlbench_plug_alternate_cursor_recovery_calibration"
HELD = ROOT / "results/phase683_rlbench_plug_alternate_cursor_recovery_heldout"
DECISION = ROOT / "results/phase681_rlbench_weak_progress_selection/plug_decision.json"
PHASE665 = ROOT / "results/phase665_rlbench_strict_composite_v13_anchorfix/summary.json"
FULL = ROOT / "results/phase681_rlbench_strict_composite_v21"
FULL_WITH_PLUG = ROOT / "results/phase684_rlbench_strict_composite_v22_plug_alternates"
TASK = "plug_charger_in_power_supply"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def wait_json(path: Path) -> dict:
    while True:
        try:
            return read_json(path)
        except (OSError, json.JSONDecodeError):
            time.sleep(20)


def run(script: str, out: Path, port: int, display: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(ROOT / "scripts" / script),
               "--adapter", str(ADAPTER), "--out", str(out), "--parallel", "4",
               "--port-base", str(port), "--display-base", str(display)]
    with (out / "launcher.log").open("ab", buffering=0) as log:
        return subprocess.run(command, cwd=ROOT, stdout=log,
                              stderr=subprocess.STDOUT, check=False).returncode


def metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(start: int, end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(start, end):
        rollout = read_json(
            BASELINE / f"{TASK}_seed{seed}" / f"{TASK}.json"
        )["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def script_running(script: str) -> bool:
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = entry.read_bytes().replace(b"\0", b" ").decode(errors="ignore")
            if script in command:
                return True
        except OSError:
            pass
    return False


def main() -> None:
    cal = wait_json(CAL / "summary.json")
    cal_successes, cal_errors = metrics(cal)
    baseline_cal = baseline_metrics(730072, 730076)
    if cal_successes > baseline_cal[0] and cal_errors <= baseline_cal[1]:
        if not (HELD / "summary.json").is_file():
            while run("run_phase683_rlbench_plug_alternate_cursor_recovery_heldout.py",
                      HELD, 52500, 7090) != 0:
                time.sleep(30)
        held_successes, held_errors = metrics(wait_json(HELD / "summary.json"))
        baseline_held = baseline_metrics(730076, 730080)
        accepted = (cal_successes + held_successes > baseline_cal[0] + baseline_held[0]
                    and cal_errors + held_errors <= baseline_cal[1] + baseline_held[1])
        decision = {
            "accepted": accepted,
            "reason": "strict_eight_seed_improvement" if accepted else "heldout_gate_rejected",
            "selected_calibration_variant": {
                "name": "task_aware_alternate_cursor_1.0", "threshold": 1.0,
                "successes": cal_successes, "errors": cal_errors,
            },
            "heldout": {"candidate_successes": held_successes,
                        "candidate_errors": held_errors,
                        "baseline_successes": baseline_held[0],
                        "baseline_errors": baseline_held[1]},
            "combined": {"candidate_successes": cal_successes + held_successes,
                         "candidate_errors": cal_errors + held_errors,
                         "baseline_successes": baseline_cal[0] + baseline_held[0],
                         "baseline_errors": baseline_cal[1] + baseline_held[1]},
            "heldout_run": True, "official_validation_used": False,
            "sealed_test_used": False,
        }
    else:
        decision = {
            "accepted": False, "reason": "task_aware_alternates_no_calibration_improvement",
            "calibration_baseline": {"successes": baseline_cal[0], "errors": baseline_cal[1]},
            "calibration_candidate": {"successes": cal_successes, "errors": cal_errors},
            "heldout_run": False, "official_validation_used": False,
            "sealed_test_used": False,
        }
    write_json(DECISION, decision)
    wait_json(PHASE665)
    while script_running("run_phase681_rlbench_strict_composite_v21.py"):
        time.sleep(20)
    if not (FULL / "summary.json").is_file():
        rc = run("run_phase681_rlbench_strict_composite_v21.py", FULL, 52100, 7050)
        (FULL / "launcher.returncode").write_text(f"{rc}\n")
    if decision.get("accepted", False) and not (FULL_WITH_PLUG / "summary.json").is_file():
        rc = run(
            "run_phase684_rlbench_strict_composite_v22_plug_alternates.py",
            FULL_WITH_PLUG,
            52700,
            7110,
        )
        (FULL_WITH_PLUG / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
