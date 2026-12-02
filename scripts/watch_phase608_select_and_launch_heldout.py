#!/usr/bin/env python3
"""Select Phase608 on calibration only, then run one held-out development gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "put_umbrella_in_umbrella_stand"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
CALIBRATION = {
    "005": ROOT / "results/phase608_rlbench_put_directional_wam_residual_w005_calibration",
    "010": ROOT / "results/phase608_rlbench_put_directional_wam_residual_w010_calibration",
}
SELECTION = ROOT / "results/phase608_rlbench_put_directional_wam_residual_selection"


def load(path: Path) -> dict | None:
    try:
        value = json.loads((path / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if value.get("per_task", {}).get(TASK, {}).get("trials") == 4 else None


def score(summary: dict) -> int:
    return int(summary["per_task"][TASK]["successes"])


def write_decision(payload: dict) -> None:
    SELECTION.mkdir(parents=True, exist_ok=True)
    target = SELECTION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    summaries = {}
    while len(summaries) != len(CALIBRATION):
        for variant, path in CALIBRATION.items():
            if variant not in summaries and (value := load(path)) is not None:
                summaries[variant] = value
        if len(summaries) != len(CALIBRATION):
            time.sleep(20)
    scores = {variant: score(value) for variant, value in summaries.items()}
    selected = max(scores, key=lambda variant: (scores[variant], -int(variant)))
    if scores[selected] <= 1:
        write_decision({
            "accepted": False,
            "reason": "no_strict_calibration_improvement",
            "calibration": {"candidates": scores, "baseline": 1},
            "heldout_run": False,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    heldout = ROOT / f"results/phase609_rlbench_put_directional_wam_residual_w{selected}_heldout"
    heldout.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE608_WEIGHT"] = selected
    command = [
        sys.executable, "-u",
        str(ROOT / "scripts/run_phase609_rlbench_put_directional_wam_residual_heldout.py"),
        "--adapter", str(ADAPTER), "--out", str(heldout), "--parallel", "4",
        "--port-base", "43500", "--display-base", "6110",
    ]
    with (heldout / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, stdout=log,
            stderr=subprocess.STDOUT, check=False,
        )
    heldout_summary = load(heldout)
    if completed.returncode != 0 or heldout_summary is None:
        write_decision({
            "accepted": False,
            "reason": "heldout_execution_incomplete",
            "selected_weight": selected,
            "calibration": {"candidates": scores, "baseline": 1},
            "heldout_run": True,
            "heldout_returncode": completed.returncode,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    heldout_score = score(heldout_summary)
    accepted = heldout_score >= 1
    write_decision({
        "accepted": accepted,
        "reason": (
            "strict_calibration_improvement_and_heldout_success"
            if accepted else "no_heldout_success"
        ),
        "selected_weight": selected,
        "calibration": {"candidates": scores, "baseline": 1},
        "heldout": {"candidate": heldout_score, "baseline": 0},
        "heldout_run": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
