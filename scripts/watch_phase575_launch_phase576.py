#!/usr/bin/env python3
"""Select Phase575 per-task winners and gate only those on Phase576."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SCRIPT = ROOT / "scripts/run_phase575_576_rlbench_composed_taskwise_gate.py"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
PHASE575 = ROOT / "results/phase575_rlbench_composed_taskwise_calibration"
PHASE576 = ROOT / "results/phase576_rlbench_composed_taskwise_heldout"
TASKS = (
    "toilet_seat_down", "take_umbrella_out_of_umbrella_stand",
    "slide_cabinet_open", "close_fridge", "pick_and_lift", "open_box",
    "open_microwave", "unplug_charger", "open_fridge",
)


def load_complete(path: Path, tasks: tuple[str, ...], seeds: list[int]) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("trials") != 4 * len(tasks):
        return None
    if sorted(data.get("rollout_seeds", [])) != seeds:
        return None
    if set(data.get("per_task", {})) != set(tasks):
        return None
    return data


def wait_pair(root: Path, tasks: tuple[str, ...], seeds: list[int]) -> tuple[dict, dict]:
    deadline = time.monotonic() + 8 * 60 * 60
    while time.monotonic() < deadline:
        baseline = load_complete(root / "baseline/summary.json", tasks, seeds)
        composed = load_complete(root / "composed/summary.json", tasks, seeds)
        if baseline is not None and composed is not None:
            return baseline, composed
        time.sleep(20)
    raise TimeoutError(root)


def winners(baseline: dict, composed: dict, tasks: tuple[str, ...]) -> list[str]:
    return [
        task for task in tasks
        if composed["per_task"][task]["successes"]
        > baseline["per_task"][task]["successes"]
    ]


def comparison(baseline: dict, composed: dict, tasks: tuple[str, ...]) -> dict:
    return {
        task: {
            "baseline_successes": baseline["per_task"][task]["successes"],
            "composed_successes": composed["per_task"][task]["successes"],
            "passed": composed["per_task"][task]["successes"]
            > baseline["per_task"][task]["successes"],
        }
        for task in tasks
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def launch(variant: str, tasks: tuple[str, ...], port: int, display: int):
    out = PHASE576 / variant
    out.mkdir(parents=True, exist_ok=True)
    handle = (out / "gate.log").open("wb", buffering=0)
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
        "PHASE575_VARIANT": variant,
        "PHASE575_SPLIT": "heldout",
        "PHASE575_TASKS": ",".join(tasks),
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
    baseline, composed = wait_pair(PHASE575, TASKS, list(range(730072, 730076)))
    calibration_winners = winners(baseline, composed, TASKS)
    atomic_json(PHASE575 / "decision.json", {
        "rule": "per-task composed successes strictly greater than baseline",
        "comparison": comparison(baseline, composed, TASKS),
        "heldout_tasks": calibration_winners,
    })
    if not calibration_winners:
        return
    heldout_tasks = tuple(calibration_winners)
    launched = [
        launch("baseline", heldout_tasks, 33000, 5800),
        launch("composed", heldout_tasks, 33100, 5810),
    ]
    codes = [process.wait() for process, _ in launched]
    for _, handle in launched:
        handle.close()
    if any(codes):
        raise RuntimeError(f"Phase576 runner failures: {codes}")
    baseline, composed = wait_pair(
        PHASE576, heldout_tasks, list(range(730076, 730080))
    )
    accepted = winners(baseline, composed, heldout_tasks)
    atomic_json(PHASE576 / "decision.json", {
        "calibration_winners": calibration_winners,
        "comparison": comparison(baseline, composed, heldout_tasks),
        "accepted_tasks": accepted,
        "rejected_task_adapters_are_disabled": True,
    })


if __name__ == "__main__":
    main()
