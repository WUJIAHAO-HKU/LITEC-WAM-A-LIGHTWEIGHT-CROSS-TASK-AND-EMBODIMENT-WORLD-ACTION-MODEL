#!/usr/bin/env python3
"""Launch full MT15 replay only after Phase628/629 is accepted."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DECISION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
OUT = ROOT / "results/phase630_rlbench_strict_composite_v9"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def main() -> None:
    while True:
        try: decision = json.loads(DECISION.read_text()); break
        except (OSError, json.JSONDecodeError): time.sleep(20)
    if not decision.get("accepted", False) or (OUT / "summary.json").is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u",
        str(ROOT / "scripts/run_phase630_rlbench_strict_composite_v9.py"),
        "--adapter", str(ADAPTER), "--out", str(OUT), "--parallel", "4",
        "--port-base", "45400", "--display-base", "6310"]
    with (OUT / "launcher.log").open("ab", buffering=0) as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
    (OUT / "launcher.returncode").write_text(f"{completed.returncode}\n")


if __name__ == "__main__":
    main()
