#!/usr/bin/env python3
"""Try alternate-route recovery only if direct CloseFridge PointRoute is rejected."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "close_fridge"
PRIOR = ROOT / "results/phase662_rlbench_close_fridge_point_route_selection/decision.json"
PROGRESS = ROOT / "results/phase669_rlbench_close_fridge_observation_progress/selected/summary.json"
BASELINE = ROOT / "results/phase644_rlbench_strict_composite_v13"
CAL = ROOT / "results/phase666_rlbench_close_fridge_progress_recovery_calibration"
HELD = ROOT / "results/phase667_rlbench_close_fridge_progress_recovery_heldout"
DECISION = ROOT / "results/phase666_rlbench_close_fridge_progress_recovery_selection/decision.json"
FULL_BASE = ROOT / "results/phase665_rlbench_strict_composite_v13_anchorfix/summary.json"
FULL = ROOT / "results/phase668_rlbench_strict_composite_v19"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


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


def metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(start: int, end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(start, end):
        path = BASELINE / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
        rollout = json.loads(path.read_text())["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def write_decision(payload: dict) -> None:
    DECISION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DECISION.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, DECISION)


def main() -> None:
    prior = wait_json(PRIOR)
    if prior.get("accepted", False):
        write_decision({"accepted": False, "reason": "superseded_by_accepted_direct_head",
                        "official_validation_used": False, "sealed_test_used": False})
        return
    wait_json(PROGRESS)
    while not (CAL / "summary.json").is_file():
        rc = run("run_phase666_rlbench_close_fridge_progress_recovery_calibration.py",
                 CAL, 50400, 6880)
        if rc != 0:
            time.sleep(30)
    cal = wait_json(CAL / "summary.json")
    cs, ce = metrics(cal)
    bs, be = baseline_metrics(730072, 730076)
    if cs <= bs or ce > be:
        write_decision({"accepted": False, "reason": "no_strict_calibration_improvement",
                        "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                                        "baseline_successes": bs, "baseline_errors": be},
                        "heldout_run": False, "official_validation_used": False,
                        "sealed_test_used": False})
        return
    if not (HELD / "summary.json").is_file():
        rc = run("run_phase667_rlbench_close_fridge_progress_recovery_heldout.py",
                 HELD, 50500, 6890)
        if rc != 0:
            write_decision({"accepted": False, "reason": "heldout_execution_failed",
                            "returncode": rc, "official_validation_used": False,
                            "sealed_test_used": False})
            return
    held = wait_json(HELD / "summary.json")
    hs, he = metrics(held)
    bhs, bhe = baseline_metrics(730076, 730080)
    accepted = cs + hs > bs + bhs and ce + he <= be + bhe
    write_decision({"accepted": accepted,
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
                    "sealed_test_used": False})
    if not accepted:
        return
    wait_json(FULL_BASE)
    if (FULL / "summary.json").is_file():
        return
    rc = run("run_phase668_rlbench_strict_composite_v19.py", FULL, 50600, 6900)
    (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
