#!/usr/bin/env python3
"""Gate learned OpenFridge recovery, then launch its full composite replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "open_fridge"
TRAINED = ROOT / "results/phase641_rlbench_open_fridge_observation_progress/selected/summary.json"
PUT_DECISION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
PLUG_DECISION = ROOT / "results/phase631_rlbench_plug_route51_wiggle_calibration/decision.json"
MICROWAVE_DECISION = ROOT / "results/phase634_rlbench_close_microwave_route12_rank2_calibration/decision.json"
BASELINE626 = ROOT / "results/phase626_rlbench_strict_composite_v8"
TOILET_DECISION = ROOT / "results/phase638_rlbench_toilet_up_progress_recovery_calibration/decision.json"
CALIBRATION = ROOT / "results/phase642_rlbench_open_fridge_progress_recovery_calibration"
HELDOUT = ROOT / "results/phase643_rlbench_open_fridge_progress_recovery_heldout"
FULL = ROOT / "results/phase644_rlbench_strict_composite_v13"
ROUTER_READY = ROOT / "results/progress_router_v1.ready.json"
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
    wait_json(TRAINED)
    if not (CALIBRATION / "summary.json").is_file():
        run("run_phase642_rlbench_open_fridge_progress_recovery_calibration.py",
            CALIBRATION, 46400, 6410)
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
        run("run_phase643_rlbench_open_fridge_progress_recovery_heldout.py",
            HELDOUT, 46500, 6420)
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
    put = wait_json(PUT_DECISION).get("accepted", False)
    plug = wait_json(PLUG_DECISION).get("accepted", False)
    microwave = wait_json(MICROWAVE_DECISION).get("accepted", False)
    toilet = wait_json(TOILET_DECISION).get("accepted", False)
    if toilet:
        current = ROOT / "results/phase640_rlbench_strict_composite_v12"
    elif microwave:
        current = ROOT / "results/phase636_rlbench_strict_composite_v11"
    elif plug:
        current = ROOT / "results/phase633_rlbench_strict_composite_v10"
    elif put:
        current = ROOT / "results/phase630_rlbench_strict_composite_v9"
    else:
        current = BASELINE626
    wait_json(current / "summary.json")
    wait_json(ROUTER_READY)
    if (FULL / "summary.json").is_file():
        return
    rc = run("run_phase644_rlbench_strict_composite_v13.py", FULL, 46600, 6440)
    (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
