#!/usr/bin/env python3
"""Launch the Phase545 holdout only after Phase543 passes its fixed gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CALIBRATION_SUMMARY = (
    ROOT
    / "results/phase543_rlbench_open_microwave_rgbd_alignment_calibration"
    / "summary.json"
)
HELDOUT_OUTPUT = (
    ROOT
    / "results/phase545_rlbench_open_microwave_rgbd_alignment_heldout"
)
ADAPTER = (
    ROOT
    / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
CALIBRATION_PASS_SUCCESSES = 2


def main() -> None:
    if not CALIBRATION_SUMMARY.is_file():
        print(f"Phase545 skipped: missing {CALIBRATION_SUMMARY}", flush=True)
        return
    summary = json.loads(CALIBRATION_SUMMARY.read_text())
    successes = int(summary.get("successes", -1))
    trials = int(summary.get("trials", -1))
    if trials != 4 or successes < CALIBRATION_PASS_SUCCESSES:
        print(
            "Phase545 skipped: Phase543 calibration gate requires at least "
            f"{CALIBRATION_PASS_SUCCESSES}/4, observed {successes}/{trials}",
            flush=True,
        )
        return
    print(f"Phase543 passed at {successes}/{trials}; launching Phase545", flush=True)
    HELDOUT_OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            str(PYTHON),
            "-u",
            str(ROOT / "scripts/run_phase545_rlbench_open_microwave_rgbd_alignment_heldout.py"),
            "--adapter",
            str(ADAPTER),
            "--out",
            str(HELDOUT_OUTPUT),
            "--parallel",
            "4",
            "--port-base",
            "46000",
            "--display-base",
            "7600",
        ],
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
