#!/usr/bin/env python3
"""Select the simplest improving Slide RGB-D variant, then run heldout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CALIBRATION = {
    "reference": ROOT / "results/phase589a_rlbench_slide_rgbd_reference_calibration",
    "global_train_prior": ROOT / "results/phase589b_rlbench_slide_rgbd_global_calibration",
}
SELECTION = ROOT / "results/phase589_rlbench_slide_rgbd_selection"
HELDOUT = ROOT / "results/phase590_rlbench_slide_rgbd_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
TASK = "slide_cabinet_open"


def load_summary(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text())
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
        for variant, directory in CALIBRATION.items():
            if variant not in summaries:
                value = load_summary(directory / "summary.json")
                if value is not None:
                    summaries[variant] = value
        if len(summaries) != len(CALIBRATION):
            time.sleep(20)
    scores = {variant: score(summary) for variant, summary in summaries.items()}
    # Tie-break toward the tighter reference detector.
    selected = max(scores, key=lambda variant: (scores[variant], variant == "reference"))
    if scores[selected] <= 0:
        write_decision({
            "accepted": False,
            "reason": "no_calibration_variant_improved",
            "calibration_scores": scores,
            "heldout_run": False,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    HELDOUT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE589_SPLIT"] = "heldout"
    environment["PHASE589_VARIANT"] = selected
    command = [
        sys.executable, "-u",
        str(ROOT / "scripts/run_phase589_rlbench_slide_rgbd_alignment_gate.py"),
        "--adapter", str(ADAPTER), "--out", str(HELDOUT), "--parallel", "4",
        "--port-base", "34000", "--display-base", "5900",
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
            "calibration_scores": scores,
            "selected_variant": selected,
            "heldout_run": True,
            "heldout_returncode": completed.returncode,
            "official_validation_used": False,
            "sealed_test_used": False,
        })
        return
    heldout_score = score(heldout)
    accepted = heldout_score >= 2
    write_decision({
        "accepted": accepted,
        "reason": (
            "strict_total_improvement_without_heldout_regression"
            if accepted else "heldout_regression"
        ),
        "calibration_scores": scores,
        "selected_variant": selected,
        "heldout": {"candidate": heldout_score, "baseline": 2},
        "heldout_run": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
