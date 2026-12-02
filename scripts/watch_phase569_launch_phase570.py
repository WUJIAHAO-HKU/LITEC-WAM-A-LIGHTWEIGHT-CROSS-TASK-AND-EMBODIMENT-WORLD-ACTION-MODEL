#!/usr/bin/env python3
"""Wait for Phase569, enforce its preregistered gate, then optionally run Phase570."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SCRIPT = ROOT / "scripts/run_phase569_570_rlbench_route_metric_gate.py"
ADAPTER = (
    ROOT
    / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)
PHASE569 = ROOT / "results/phase569_rlbench_route_metric_calibration"
PHASE570 = ROOT / "results/phase570_rlbench_route_metric_heldout"
TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_fridge",
)


def load_complete(path: Path, expected_seeds: list[int]) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("trials") != 16 or sorted(data.get("rollout_seeds", [])) != expected_seeds:
        return None
    if set(data.get("per_task", {})) != set(TASKS):
        return None
    return data


def decision(baseline: dict, metric: dict) -> dict:
    drops = {
        task: baseline["per_task"][task]["successes"]
        - metric["per_task"][task]["successes"]
        for task in TASKS
    }
    passed = metric["successes"] > baseline["successes"] and max(drops.values()) <= 1
    return {
        "passed": passed,
        "rule": {
            "aggregate_successes": "metric_strictly_greater_than_baseline",
            "maximum_allowed_per_task_success_drop": 1,
            "tie_policy": "retain_phase546_baseline",
        },
        "baseline_successes": baseline["successes"],
        "metric_successes": metric["successes"],
        "per_task_success_drop": drops,
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def wait_for_pair(root: Path, expected_seeds: list[int]) -> tuple[dict, dict]:
    deadline = time.monotonic() + 6 * 60 * 60
    while time.monotonic() < deadline:
        baseline = load_complete(root / "baseline/summary.json", expected_seeds)
        metric = load_complete(root / "metric/summary.json", expected_seeds)
        if baseline is not None and metric is not None:
            return baseline, metric
        time.sleep(20)
    raise TimeoutError(f"timed out waiting for complete summaries under {root}")


def launch_heldout(variant: str, port: int, display: int) -> subprocess.Popen:
    out = PHASE570 / variant
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / "gate.log").open("wb", buffering=0)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
        "PHASE569_VARIANT": variant,
        "PHASE569_SPLIT": "heldout",
    })
    process = subprocess.Popen(
        [
            str(PYTHON), "-u", str(SCRIPT),
            "--adapter", str(ADAPTER), "--out", str(out),
            "--parallel", "4", "--port-base", str(port),
            "--display-base", str(display),
        ],
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    process._phase_log_handle = handle  # keep the descriptor alive until wait
    return process


def main() -> None:
    baseline, metric = wait_for_pair(PHASE569, list(range(730072, 730076)))
    calibration = decision(baseline, metric)
    atomic_json(PHASE569 / "decision.json", calibration)
    if not calibration["passed"]:
        return

    processes = [
        launch_heldout("baseline", 32200, 5720),
        launch_heldout("metric", 32300, 5730),
    ]
    return_codes = [process.wait() for process in processes]
    for process in processes:
        process._phase_log_handle.close()
    if any(return_codes):
        raise RuntimeError(f"Phase570 runner failures: {return_codes}")
    baseline, metric = wait_for_pair(PHASE570, list(range(730076, 730080)))
    heldout = decision(baseline, metric)
    heldout["calibration_passed"] = True
    atomic_json(PHASE570 / "decision.json", heldout)


if __name__ == "__main__":
    main()
