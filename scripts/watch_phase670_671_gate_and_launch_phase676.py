#!/usr/bin/env python3
"""Serialize weak-task gates, then launch one combined MT15 replay."""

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
FULL_BASE = ROOT / "results/phase665_rlbench_strict_composite_v13_anchorfix/summary.json"
FULL = ROOT / "results/phase676_rlbench_strict_composite_v20"
SPECS = (
    {
        "task": "plug_charger_in_power_supply",
        "ready": ROOT / "results/phase670_rlbench_plug_observation_progress/selected/summary.json",
        "cal": ROOT / "results/phase672_rlbench_plug_progress_recovery_calibration",
        "held": ROOT / "results/phase673_rlbench_plug_progress_recovery_heldout",
        "decision": ROOT / "results/phase672_rlbench_plug_progress_recovery_selection/decision.json",
        "cal_script": "run_phase672_rlbench_plug_progress_recovery_calibration.py",
        "held_script": "run_phase673_rlbench_plug_progress_recovery_heldout.py",
        "port": 50700, "display": 6910,
    },
    {
        "task": "put_umbrella_in_umbrella_stand",
        "ready": ROOT / "results/phase671_rlbench_put_observation_progress/selected/summary.json",
        "cal": ROOT / "results/phase674_rlbench_put_progress_recovery_calibration",
        "held": ROOT / "results/phase675_rlbench_put_progress_recovery_heldout",
        "decision": ROOT / "results/phase674_rlbench_put_progress_recovery_selection/decision.json",
        "cal_script": "run_phase674_rlbench_put_progress_recovery_calibration.py",
        "held_script": "run_phase675_rlbench_put_progress_recovery_heldout.py",
        "port": 50900, "display": 6930,
    },
)


def wait_json(path: Path) -> dict:
    while True:
        try:
            return json.loads(path.read_text())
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


def metrics(task: str, summary: dict) -> tuple[int, int]:
    row = summary["per_task"][task]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(task: str, start: int, end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(start, end):
        rollout = json.loads((BASELINE / f"{task}_seed{seed}" / f"{task}.json").read_text())["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def gate(spec: dict) -> None:
    wait_json(spec["ready"])
    while not (spec["cal"] / "summary.json").is_file():
        rc = run(spec["cal_script"], spec["cal"], spec["port"], spec["display"])
        if rc != 0:
            time.sleep(30)
    cal = wait_json(spec["cal"] / "summary.json")
    cs, ce = metrics(spec["task"], cal)
    bs, be = baseline_metrics(spec["task"], 730072, 730076)
    if cs <= bs or ce > be:
        write_json(spec["decision"], {
            "accepted": False, "reason": "no_strict_calibration_improvement",
            "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                            "baseline_successes": bs, "baseline_errors": be},
            "heldout_run": False, "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    while not (spec["held"] / "summary.json").is_file():
        rc = run(spec["held_script"], spec["held"], spec["port"] + 100,
                 spec["display"] + 10)
        if rc != 0:
            time.sleep(30)
    held = wait_json(spec["held"] / "summary.json")
    hs, he = metrics(spec["task"], held)
    bhs, bhe = baseline_metrics(spec["task"], 730076, 730080)
    accepted = cs + hs > bs + bhs and ce + he <= be + bhe
    write_json(spec["decision"], {
        "accepted": accepted,
        "reason": "strict_eight_seed_improvement" if accepted
                  else "no_strict_eight_seed_improvement",
        "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                        "baseline_successes": bs, "baseline_errors": be},
        "heldout": {"candidate_successes": hs, "candidate_errors": he,
                    "baseline_successes": bhs, "baseline_errors": bhe},
        "combined": {"candidate_successes": cs + hs,
                     "candidate_errors": ce + he,
                     "baseline_successes": bs + bhs,
                     "baseline_errors": be + bhe},
        "heldout_run": True, "official_validation_used": False,
        "sealed_test_used": False,
    })


def main() -> None:
    for spec in SPECS:
        gate(spec)
    wait_json(FULL_BASE)
    if (FULL / "summary.json").is_file():
        return
    rc = run("run_phase676_rlbench_strict_composite_v20.py", FULL, 51100, 6950)
    (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
