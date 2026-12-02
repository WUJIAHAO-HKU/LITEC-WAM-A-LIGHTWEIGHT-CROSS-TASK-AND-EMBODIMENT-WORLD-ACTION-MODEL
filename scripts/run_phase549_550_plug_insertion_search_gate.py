#!/usr/bin/env python3
"""Run Phase549 and unlock Phase550 only after the fixed calibration gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = (
    ROOT
    / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)
CALIBRATION_OUT = ROOT / "results/phase549_rlbench_plug_insertion_search_calibration"
HELDOUT_OUT = ROOT / "results/phase550_rlbench_plug_insertion_search_heldout"


def run(script: str, out: Path, port: int, display: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        [
            str(PYTHON),
            "-u",
            str(ROOT / "scripts" / script),
            "--adapter",
            str(ADAPTER),
            "--out",
            str(out),
            "--parallel",
            "4",
            "--port-base",
            str(port),
            "--display-base",
            str(display),
        ],
        cwd=ROOT,
    )


def main() -> None:
    run(
        "run_phase549_rlbench_plug_insertion_search_calibration.py",
        CALIBRATION_OUT,
        46500,
        7700,
    )
    summary = json.loads((CALIBRATION_OUT / "summary.json").read_text())
    successes = int(summary.get("successes", -1))
    trials = int(summary.get("trials", -1))
    if trials != 4 or successes < 1:
        print(
            "Phase550 skipped: Phase549 requires at least 1/4, "
            f"observed {successes}/{trials}",
            flush=True,
        )
        return
    print(f"Phase549 passed at {successes}/{trials}; launching Phase550", flush=True)
    run(
        "run_phase550_rlbench_plug_insertion_search_heldout.py",
        HELDOUT_OUT,
        46520,
        7720,
    )


if __name__ == "__main__":
    main()
