#!/usr/bin/env python3
"""Enforce the Phase572 calibration gate and optionally launch Phase573."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SCRIPT = ROOT / "scripts/run_phase572_573_rlbench_costaware_open_fridge_gate.py"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
PHASE572 = ROOT / "results/phase572_rlbench_costaware_open_fridge_calibration"
PHASE573 = ROOT / "results/phase573_rlbench_costaware_open_fridge_heldout"
TASK = "open_fridge"


def load_complete(path: Path, seeds: list[int]) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("trials") != 4 or sorted(data.get("rollout_seeds", [])) != seeds:
        return None
    if set(data.get("per_task", {})) != {TASK}:
        return None
    return data


def wait_pair(root: Path, seeds: list[int]) -> tuple[dict, dict]:
    deadline = time.monotonic() + 6 * 60 * 60
    while time.monotonic() < deadline:
        baseline = load_complete(root / "baseline/summary.json", seeds)
        costaware = load_complete(root / "costaware/summary.json", seeds)
        if baseline is not None and costaware is not None:
            return baseline, costaware
        time.sleep(20)
    raise TimeoutError(root)


def decision(baseline: dict, costaware: dict) -> dict:
    return {
        "passed": costaware["successes"] > baseline["successes"],
        "rule": "costaware_successes_strictly_greater_than_baseline; tie retains Phase546",
        "baseline_successes": baseline["successes"],
        "costaware_successes": costaware["successes"],
        "trials_each": 4,
    }


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def launch(variant: str, port: int, display: int) -> tuple[subprocess.Popen, object]:
    out = PHASE573 / variant
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / "gate.log").open("wb", buffering=0)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
        "PHASE572_VARIANT": variant,
        "PHASE572_SPLIT": "heldout",
    })
    process = subprocess.Popen(
        [str(PYTHON), "-u", str(SCRIPT), "--adapter", str(ADAPTER),
         "--out", str(out), "--parallel", "4", "--port-base", str(port),
         "--display-base", str(display)],
        cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, handle


def main() -> None:
    baseline, costaware = wait_pair(PHASE572, list(range(730072, 730076)))
    calibration = decision(baseline, costaware)
    write_json(PHASE572 / "decision.json", calibration)
    if not calibration["passed"]:
        return
    launched = [launch("baseline", 32600, 5760), launch("costaware", 32700, 5770)]
    codes = [process.wait() for process, _ in launched]
    for _, handle in launched:
        handle.close()
    if any(codes):
        raise RuntimeError(f"Phase573 runner failures: {codes}")
    baseline, costaware = wait_pair(PHASE573, list(range(730076, 730080)))
    heldout = decision(baseline, costaware)
    heldout["calibration_passed"] = True
    write_json(PHASE573 / "decision.json", heldout)


if __name__ == "__main__":
    main()
