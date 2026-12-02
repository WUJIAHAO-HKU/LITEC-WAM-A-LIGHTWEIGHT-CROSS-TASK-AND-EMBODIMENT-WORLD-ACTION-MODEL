#!/usr/bin/env python3
"""Compare route-masked Put release to Phase626 and gate held-out."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "put_umbrella_in_umbrella_stand"
BASELINE = ROOT / "results/phase626_rlbench_strict_composite_v8"
CALIBRATION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration"
HELDOUT = ROOT / "results/phase629_rlbench_put_route28_settled_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def load_summary(path: Path) -> dict | None:
    try: value = json.loads((path / "summary.json").read_text())
    except (OSError, json.JSONDecodeError): return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") in {4, 8} else None


def candidate_metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(seed_start: int, seed_end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(seed_start, seed_end):
        path = BASELINE / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
        rollout = json.loads(path.read_text())["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def decide(payload: dict) -> None:
    target = CALIBRATION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while load_summary(BASELINE) is None:
        time.sleep(30)
    while (calibration := load_summary(CALIBRATION)) is None:
        time.sleep(20)
    cs, ce = candidate_metrics(calibration)
    bs, be = baseline_metrics(730072, 730076)
    if cs <= bs or ce > be:
        decide({"accepted": False, "reason": "no_strict_calibration_improvement",
                "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                                "baseline_successes": bs, "baseline_errors": be},
                "heldout_run": False, "official_validation_used": False,
                "sealed_test_used": False})
        return
    HELDOUT.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u",
        str(ROOT / "scripts/run_phase629_rlbench_put_route28_settled_heldout.py"),
        "--adapter", str(ADAPTER), "--out", str(HELDOUT), "--parallel", "4",
        "--port-base", "45300", "--display-base", "6300"]
    with (HELDOUT / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
    heldout = load_summary(HELDOUT)
    if completed.returncode != 0 or heldout is None:
        decide({"accepted": False, "reason": "heldout_execution_incomplete",
                "heldout_run": True, "heldout_returncode": completed.returncode,
                "official_validation_used": False, "sealed_test_used": False})
        return
    hs, he = candidate_metrics(heldout)
    bhs, bhe = baseline_metrics(730076, 730080)
    candidate_total, baseline_total = cs + hs, bs + bhs
    candidate_errors, baseline_errors = ce + he, be + bhe
    accepted = candidate_total > baseline_total and candidate_errors <= baseline_errors
    decide({"accepted": accepted,
        "reason": "strict_eight_seed_improvement" if accepted else "no_strict_eight_seed_improvement",
        "calibration": {"candidate_successes": cs, "candidate_errors": ce,
                        "baseline_successes": bs, "baseline_errors": be},
        "heldout": {"candidate_successes": hs, "candidate_errors": he,
                    "baseline_successes": bhs, "baseline_errors": bhe},
        "combined": {"candidate_successes": candidate_total,
                     "candidate_errors": candidate_errors,
                     "baseline_successes": baseline_total,
                     "baseline_errors": baseline_errors},
        "heldout_run": True, "official_validation_used": False,
        "sealed_test_used": False})


if __name__ == "__main__":
    main()
