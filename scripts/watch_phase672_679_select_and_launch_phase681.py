#!/usr/bin/env python3
"""Select one weak-task recovery variant on calibration, gate it once, replay MT15."""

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
PHASE665 = ROOT / "results/phase665_rlbench_strict_composite_v13_anchorfix/summary.json"
FULL = ROOT / "results/phase681_rlbench_strict_composite_v21"
DECISION_ROOT = ROOT / "results/phase681_rlbench_weak_progress_selection"
SPECS = (
    {
        "task": "plug_charger_in_power_supply", "label": "plug",
        "decision": DECISION_ROOT / "plug_decision.json",
        "variants": (
            {"name": "learned_incomplete_0.98", "threshold": 0.98,
             "cal": ROOT / "results/phase672_rlbench_plug_progress_recovery_calibration",
             "cal_script": "run_phase672_rlbench_plug_progress_recovery_calibration.py",
             "held": ROOT / "results/phase673_rlbench_plug_progress_recovery_heldout",
             "held_script": "run_phase673_rlbench_plug_progress_recovery_heldout.py"},
            {"name": "cursor_incomplete_1.0", "threshold": 1.0,
             "cal": ROOT / "results/phase677_rlbench_plug_forced_cursor_recovery_calibration",
             "cal_script": "run_phase677_rlbench_plug_forced_cursor_recovery_calibration.py",
             "held": ROOT / "results/phase678_rlbench_plug_forced_cursor_recovery_heldout",
             "held_script": "run_phase678_rlbench_plug_forced_cursor_recovery_heldout.py"},
        ),
        "port": 51700, "display": 7010,
    },
    {
        "task": "put_umbrella_in_umbrella_stand", "label": "put",
        "decision": DECISION_ROOT / "put_decision.json",
        "variants": (
            {"name": "learned_incomplete_0.98", "threshold": 0.98,
             "cal": ROOT / "results/phase674_rlbench_put_progress_recovery_calibration",
             "cal_script": "run_phase674_rlbench_put_progress_recovery_calibration.py",
             "held": ROOT / "results/phase675_rlbench_put_progress_recovery_heldout",
             "held_script": "run_phase675_rlbench_put_progress_recovery_heldout.py"},
            {"name": "cursor_incomplete_1.0", "threshold": 1.0,
             "cal": ROOT / "results/phase679_rlbench_put_forced_cursor_recovery_calibration",
             "cal_script": "run_phase679_rlbench_put_forced_cursor_recovery_calibration.py",
             "held": ROOT / "results/phase680_rlbench_put_forced_cursor_recovery_heldout",
             "held_script": "run_phase680_rlbench_put_forced_cursor_recovery_heldout.py"},
        ),
        "port": 51900, "display": 7030,
    },
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def script_running(script: str) -> bool:
    for entry in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if script in entry.read_bytes().replace(b"\0", b" ").decode(errors="ignore"):
                return True
        except OSError:
            pass
    return False


def run(script: str, out: Path, port: int, display: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(ROOT / "scripts" / script),
               "--adapter", str(ADAPTER), "--out", str(out), "--parallel", "4",
               "--port-base", str(port), "--display-base", str(display)]
    with (out / "launcher.log").open("ab", buffering=0) as log:
        return subprocess.run(command, cwd=ROOT, stdout=log,
                              stderr=subprocess.STDOUT, check=False).returncode


def ensure_summary(variant: dict, split: str, port: int, display: int) -> dict:
    out = variant[split]
    script = variant[f"{split}_script"]
    summary = out / "summary.json"
    while not summary.is_file():
        if script_running(script):
            time.sleep(20)
            continue
        if run(script, out, port, display) != 0:
            time.sleep(30)
    return read_json(summary)


def metrics(task: str, summary: dict) -> tuple[int, int]:
    row = summary["per_task"][task]
    return int(row["successes"]), int(row["errors"])


def baseline_metrics(task: str, start: int, end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(start, end):
        path = BASELINE / f"{task}_seed{seed}" / f"{task}.json"
        rollout = read_json(path)["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def select_and_gate(spec: dict) -> dict:
    if spec["decision"].is_file():
        return read_json(spec["decision"])
    baseline_cal = baseline_metrics(spec["task"], 730072, 730076)
    rows = []
    for index, variant in enumerate(spec["variants"]):
        summary = ensure_summary(variant, "cal", spec["port"] + index * 20,
                                 spec["display"] + index * 10)
        successes, errors = metrics(spec["task"], summary)
        rows.append({"variant": variant, "successes": successes, "errors": errors})
    eligible = [row for row in rows if row["successes"] > baseline_cal[0]
                and row["errors"] <= baseline_cal[1]]
    if not eligible:
        decision = {
            "accepted": False, "reason": "no_calibration_variant_improved",
            "calibration_baseline": {"successes": baseline_cal[0], "errors": baseline_cal[1]},
            "calibration_candidates": [
                {"name": row["variant"]["name"], "threshold": row["variant"]["threshold"],
                 "successes": row["successes"], "errors": row["errors"]}
                for row in rows
            ],
            "heldout_run": False, "official_validation_used": False,
            "sealed_test_used": False,
        }
        write_json(spec["decision"], decision)
        return decision
    selected = max(eligible, key=lambda row: (row["successes"], -row["errors"],
                                               -row["variant"]["threshold"]))
    variant = selected["variant"]
    held = ensure_summary(variant, "held", spec["port"] + 100, spec["display"] + 20)
    held_successes, held_errors = metrics(spec["task"], held)
    baseline_held = baseline_metrics(spec["task"], 730076, 730080)
    accepted = (selected["successes"] + held_successes > baseline_cal[0] + baseline_held[0]
                and selected["errors"] + held_errors <= baseline_cal[1] + baseline_held[1])
    decision = {
        "accepted": accepted,
        "reason": "strict_eight_seed_improvement" if accepted else "heldout_gate_rejected",
        "selected_calibration_variant": {
            "name": variant["name"], "threshold": variant["threshold"],
            "successes": selected["successes"], "errors": selected["errors"],
        },
        "heldout": {"candidate_successes": held_successes, "candidate_errors": held_errors,
                    "baseline_successes": baseline_held[0], "baseline_errors": baseline_held[1]},
        "combined": {"candidate_successes": selected["successes"] + held_successes,
                     "candidate_errors": selected["errors"] + held_errors,
                     "baseline_successes": baseline_cal[0] + baseline_held[0],
                     "baseline_errors": baseline_cal[1] + baseline_held[1]},
        "calibration_candidates": [
            {"name": row["variant"]["name"], "threshold": row["variant"]["threshold"],
             "successes": row["successes"], "errors": row["errors"]}
            for row in rows
        ],
        "heldout_run": True, "official_validation_used": False,
        "sealed_test_used": False,
    }
    write_json(spec["decision"], decision)
    return decision


def main() -> None:
    for spec in SPECS:
        select_and_gate(spec)
    while not PHASE665.is_file():
        time.sleep(20)
    if not (FULL / "summary.json").is_file():
        rc = run("run_phase681_rlbench_strict_composite_v21.py", FULL, 52100, 7050)
        (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
