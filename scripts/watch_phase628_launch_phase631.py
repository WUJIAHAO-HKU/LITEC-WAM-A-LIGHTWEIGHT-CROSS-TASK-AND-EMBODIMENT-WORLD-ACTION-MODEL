#!/usr/bin/env python3
"""Run strict Plug route-51 gate after Put selection, then launch full replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "plug_charger_in_power_supply"
PUT_DECISION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
BASELINE626 = ROOT / "results/phase626_rlbench_strict_composite_v8"
CALIBRATION = ROOT / "results/phase631_rlbench_plug_route51_wiggle_calibration"
HELDOUT = ROOT / "results/phase632_rlbench_plug_route51_wiggle_heldout"
FULL = ROOT / "results/phase633_rlbench_strict_composite_v10"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def wait_json(path: Path) -> dict:
    while True:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            time.sleep(20)


def metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(seed_start: int, seed_end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(seed_start, seed_end):
        path = BASELINE626 / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
        rollout = json.loads(path.read_text())["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def run(script: str, out: Path, port: int, display: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(ROOT / "scripts" / script),
               "--adapter", str(ADAPTER), "--out", str(out), "--parallel", "4",
               "--port-base", str(port), "--display-base", str(display)]
    with (out / "launcher.log").open("ab", buffering=0) as log:
        return subprocess.run(command, cwd=ROOT, stdout=log,
                              stderr=subprocess.STDOUT, check=False).returncode


def write_decision(payload: dict) -> None:
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    put_decision = wait_json(PUT_DECISION)
    if not (CALIBRATION / "summary.json").is_file():
        run("run_phase631_rlbench_plug_route51_wiggle_calibration.py",
            CALIBRATION, 45500, 6320)
    calibration = wait_json(CALIBRATION / "summary.json")
    cs, ce = metrics(calibration)
    bs, be = baseline_metrics(730072, 730076)
    if cs <= bs or ce > be:
        write_decision({"accepted": False,
                        "reason": "no_strict_calibration_improvement",
                        "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                                        "baseline_successes": bs, "baseline_errors": be},
                        "heldout_run": False, "official_validation_used": False,
                        "sealed_test_used": False})
        return
    if not (HELDOUT / "summary.json").is_file():
        run("run_phase632_rlbench_plug_route51_wiggle_heldout.py",
            HELDOUT, 45600, 6330)
    heldout = wait_json(HELDOUT / "summary.json")
    hs, he = metrics(heldout)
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
    current_baseline = (ROOT / "results/phase630_rlbench_strict_composite_v9"
                        if put_decision.get("accepted", False) else BASELINE626)
    wait_json(current_baseline / "summary.json")
    if (FULL / "summary.json").is_file():
        return
    rc = run("run_phase633_rlbench_strict_composite_v10.py", FULL, 45700, 6340)
    (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
