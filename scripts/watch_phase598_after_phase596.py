#!/usr/bin/env python3
"""Run/select OpenFridge RGB-D variants after Phase596 frees capacity."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = ROOT / "results/phase596_rlbench_strict_composite_v4/summary.json"
CALIBRATION = {
    "local": ROOT / "results/phase598a_rlbench_open_fridge_local_calibration",
    "coarse_local": ROOT / "results/phase598b_rlbench_open_fridge_coarse_calibration",
}
SELECTION = ROOT / "results/phase598_rlbench_open_fridge_selection"
HELDOUT = ROOT / "results/phase599_rlbench_open_fridge_rgbd_heldout"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SCRIPT = ROOT / "scripts/run_phase598_rlbench_open_fridge_rgbd_gate.py"
TASK = "open_fridge"


def load(path: Path, trials: int) -> dict | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if int(value.get("trials", -1)) == trials else None


def score(summary: dict) -> int:
    return int(summary["per_task"][TASK]["successes"])


def run(variant: str, split: str, out: Path, port: int, display: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE598_VARIANT"] = variant
    environment["PHASE598_SPLIT"] = split
    with (out / "launcher.log").open("ab", buffering=0) as log:
        subprocess.run([
            "/root/miniconda3/envs/libero/bin/python", "-u", str(SCRIPT),
            "--adapter", str(ADAPTER), "--out", str(out), "--parallel", "4",
            "--port-base", str(port), "--display-base", str(display),
        ], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            check=False)


def write(payload: dict) -> None:
    SELECTION.mkdir(parents=True, exist_ok=True)
    target = SELECTION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    while load(SOURCE, 120) is None:
        time.sleep(30)
    processes = []
    for variant, port, display in (
        ("local", 36200, 5980), ("coarse_local", 36300, 5984)
    ):
        process = subprocess.Popen([
            "/root/miniconda3/envs/libero/bin/python", "-c",
            (
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, '/root/blockdata/SparseRoute-WAM-Paper/scripts'); "
                "from watch_phase598_after_phase596 import run; "
                f"run('{variant}', 'calibration', Path('{CALIBRATION[variant]}'), {port}, {display})"
            ),
        ], cwd=ROOT, env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}"})
        processes.append(process)
    codes = [process.wait() for process in processes]
    if any(codes):
        write({"accepted": False, "reason": "calibration_execution_failure", "codes": codes})
        return
    summaries = {
        variant: load(directory / "summary.json", 4)
        for variant, directory in CALIBRATION.items()
    }
    if any(value is None for value in summaries.values()):
        write({"accepted": False, "reason": "calibration_summary_missing"})
        return
    scores = {variant: score(value) for variant, value in summaries.items()}
    selected = max(scores, key=lambda variant: (scores[variant], variant == "local"))
    if scores[selected] <= 1:
        write({
            "accepted": False, "reason": "no_calibration_variant_improved",
            "calibration_scores": scores, "heldout_run": False,
            "official_validation_used": False, "sealed_test_used": False,
        })
        return
    run(selected, "heldout", HELDOUT, 36400, 5990)
    heldout = load(HELDOUT / "summary.json", 4)
    if heldout is None:
        write({"accepted": False, "reason": "heldout_summary_missing"})
        return
    heldout_score = score(heldout)
    accepted = heldout_score >= 2
    write({
        "accepted": accepted,
        "reason": (
            "strict_total_improvement_without_heldout_regression"
            if accepted else "heldout_regression"
        ),
        "calibration_scores": scores, "selected_variant": selected,
        "heldout": {"candidate": heldout_score, "baseline": 2},
        "heldout_run": True, "official_validation_used": False,
        "sealed_test_used": False,
    })


if __name__ == "__main__":
    main()
