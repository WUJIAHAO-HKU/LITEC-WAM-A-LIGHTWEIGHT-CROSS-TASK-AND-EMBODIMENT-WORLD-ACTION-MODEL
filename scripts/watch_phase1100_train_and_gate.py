#!/usr/bin/env python3
"""Chain Phase1100 selection, Phase1101 scorer training, and Phase1102 gate."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SELECTION = ROOT / "results/phase1100_rlbench_plug_selection_routes"
SCORER_DIR = ROOT / "results/phase1101_rlbench_plug_route_outcome_scorer"
SCORER = SCORER_DIR / "route_outcome_best.pt"
GATE = ROOT / "results/phase1102_rlbench_plug_outcome_gate8"
ADAPTER = (
    ROOT / "results/phase508_rlbench_trainonly_nested_cv/"
    "seed_20260907/adapter_best.pt"
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> None:
    summaries = [SELECTION / f"rank{rank}/summary.json" for rank in range(4)]
    deadline = time.monotonic() + 8 * 60 * 60
    while not all(path.is_file() for path in summaries):
        if time.monotonic() >= deadline:
            raise TimeoutError("Phase1100 selection did not finish within eight hours")
        time.sleep(20)

    SCORER_DIR.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    with (SCORER_DIR / "train.log").open("wb", buffering=0) as handle:
        subprocess.run(
            [
                str(PYTHON), "-u",
                str(ROOT / "scripts/train_phase1101_rlbench_plug_route_outcome_scorer.py"),
                "--results", str(SELECTION),
                "--trajectory-root", str(ROOT / "data/rlbench_mt15_rgbd_pilot"),
                "--output", str(SCORER),
            ],
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )

    summary = json.loads(SCORER.with_suffix(".summary.json").read_text())
    selected = summary["selection"]["selected"]
    accepted = (
        int(selected["top1_successes"]) > int(selected["baseline_successes"])
        and float(selected["selected_blend_alpha"]) > 0.0
    )
    decision = {
        "schema": "sparseroute-wam.rlbench-phase1101-plug-route-outcome-decision.v1",
        "selection_top1_successes": int(selected["top1_successes"]),
        "selection_baseline_successes": int(selected["baseline_successes"]),
        "selection_trials": int(selected["top1_trials"]),
        "selected_blend_alpha": float(selected["selected_blend_alpha"]),
        "accepted_for_gate": accepted,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    write_json(SCORER_DIR / "decision.json", decision)
    if not accepted:
        return

    GATE.mkdir(parents=True, exist_ok=True)
    with (GATE / "driver.log").open("wb", buffering=0) as handle:
        subprocess.run(
            [
                str(PYTHON), "-u",
                str(ROOT / "scripts/run_phase1102_rlbench_plug_outcome_gate8.py"),
                "--adapter", str(ADAPTER),
                "--out", str(GATE),
                "--parallel", "4",
                "--port-base", "42000",
                "--display-base", "6200",
            ],
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
