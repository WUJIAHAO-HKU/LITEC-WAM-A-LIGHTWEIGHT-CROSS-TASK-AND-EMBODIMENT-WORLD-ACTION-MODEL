#!/usr/bin/env python3
"""Collect closed-loop success labels for bounded Put terminal XY residuals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
WORKER = ROOT / "scripts/run_phase1232_rlbench_put_selection_offset_worker.py"
DEFAULT_ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
SEEDS = tuple(range(730065, 730072))
STEP = 0.012
OFFSETS = (
    (0.0, 0.0),
    (STEP, 0.0), (-STEP, 0.0), (0.0, STEP), (0.0, -STEP),
    (STEP, STEP), (STEP, -STEP), (-STEP, STEP), (-STEP, -STEP),
)


def label(dx: float, dy: float) -> str:
    def part(value: float) -> str:
        return ("p" if value >= 0 else "m") + f"{abs(value) * 1000:.0f}mm"
    return f"x{part(dx)}_y{part(dy)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--out", type=Path, default=ROOT / "results/phase1232_rlbench_put_selection_xy_grid")
    parser.add_argument("--port-base", type=int, default=21020)
    parser.add_argument("--display-base", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for offset_index, (dx, dy) in enumerate(OFFSETS):
        jobs = []
        tag = label(dx, dy)
        for slot, seed in enumerate(SEEDS):
            destination = args.out / tag / f"seed{seed}"
            result = destination / "closed_loop_gate" / f"put_umbrella_in_umbrella_stand_seed{seed}" / "put_umbrella_in_umbrella_stand.json"
            if result.is_file():
                continue
            env = os.environ.copy()
            env.update({
                "EIWAM_PUT_SEED": str(seed),
                "EIWAM_PUT_DX": str(dx),
                "EIWAM_PUT_DY": str(dy),
                "EIWAM_PUT_LABEL": tag,
                "PYTHONPATH": str(ROOT),
            })
            command = [
                str(PYTHON), "-u", str(WORKER),
                "--adapter", str(args.adapter),
                "--out", str(destination),
                "--parallel", "1",
                "--port-base", str(args.port_base + slot),
                "--display-base", str(args.display_base + slot),
            ]
            log = destination / "launcher.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open("w")
            jobs.append((seed, result, stream, subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)))
        for seed, result, stream, process in jobs:
            returncode = process.wait()
            stream.close()
            if returncode != 0 or not result.is_file():
                rows.append({"seed": seed, "dx": dx, "dy": dy, "success": False, "error": f"worker_exit_{returncode}"})
                continue
            rollout = json.loads(result.read_text())["rollouts"][0]
            rows.append({
                "seed": seed, "dx": dx, "dy": dy,
                "success": bool(rollout["success"]),
                "steps": int(rollout["steps"]),
                "error": rollout["error"],
            })
        completed = []
        for seed in SEEDS:
            result = args.out / tag / f"seed{seed}" / "closed_loop_gate" / f"put_umbrella_in_umbrella_stand_seed{seed}" / "put_umbrella_in_umbrella_stand.json"
            if result.is_file():
                rollout = json.loads(result.read_text())["rollouts"][0]
                completed.append(bool(rollout["success"]))
        print(f"[phase1232] offset={tag} complete={len(completed)}/7 successes={sum(completed)}", flush=True)
    payload = {
        "schema": "sparseroute-wam.rlbench-phase1232-put-selection-xy-grid.v1",
        "selection_seeds": list(SEEDS),
        "offsets_m": [[dx, dy] for dx, dy in OFFSETS],
        "rows": rows,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    }
    (args.out / "grid_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
