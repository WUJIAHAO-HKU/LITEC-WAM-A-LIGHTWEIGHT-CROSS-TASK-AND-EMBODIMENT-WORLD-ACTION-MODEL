#!/usr/bin/env python3
"""Launch corrected MT15 integration after the first Phase644 replay closes."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = ROOT / "results/phase644_rlbench_strict_composite_v13/summary.json"
OUT = ROOT / "results/phase665_rlbench_strict_composite_v13_anchorfix"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def wait_json(path: Path) -> dict:
    while True:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            time.sleep(20)


def main() -> None:
    wait_json(SOURCE)
    if (OUT / "summary.json").is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u",
        str(ROOT / "scripts/run_phase665_rlbench_strict_composite_v13_anchorfix.py"),
        "--adapter", str(ADAPTER), "--out", str(OUT), "--parallel", "4",
        "--port-base", "50300", "--display-base", "6870",
    ]
    with (OUT / "launcher.log").open("ab", buffering=0) as log:
        rc = subprocess.run(command, cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT, check=False).returncode
    (OUT / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
