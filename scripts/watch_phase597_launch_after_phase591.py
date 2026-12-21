#!/usr/bin/env python3
"""Launch the final accepted composite after Phase591 releases eight workers."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE_SUMMARY = ROOT / "results/phase591_rlbench_strict_composite_v3/summary.json"
OUT = ROOT / "results/phase597_rlbench_strict_composite_v5"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def complete(path: Path) -> bool:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return int(value.get("trials", -1)) == 120


def main() -> None:
    while not complete(SOURCE_SUMMARY):
        time.sleep(30)
    OUT.mkdir(parents=True, exist_ok=True)
    command = [
        "/root/miniconda3/envs/libero/bin/python", "-u",
        str(ROOT / "scripts/run_phase597_rlbench_strict_composite_v5.py"),
        "--adapter", str(ADAPTER), "--out", str(OUT), "--parallel", "8",
        "--port-base", "36000", "--display-base", "5970",
    ]
    with (OUT / "launcher.log").open("ab", buffering=0) as log:
        subprocess.run(
            command, cwd=ROOT, env=dict(os.environ), stdout=log,
            stderr=subprocess.STDOUT, check=False,
        )


if __name__ == "__main__":
    main()
