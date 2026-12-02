#!/usr/bin/env python3
"""Select a plug route rank only if it strictly beats same-run rank0."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASE = ROOT / "results/phase553_rlbench_plug_route_rank_calibration"
RANKS = (0, 1, 2, 3)


def command(out: Path, port: int, display: int, parallel: int) -> list[str]:
    return [
        str(PYTHON), "-u",
        str(ROOT / "scripts/run_phase553_rlbench_plug_route_rank_calibration.py"),
        "--adapter", str(ADAPTER),
        "--out", str(out),
        "--parallel", str(parallel),
        "--port-base", str(port),
        "--display-base", str(display),
    ]


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    running = []
    handles = []
    for rank in RANKS:
        out = BASE / f"rank{rank}"
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PHASE553_RANK"] = str(rank)
        env["PHASE553_SPLIT"] = "calibration"
        handle = (out / "driver.log").open("wb", buffering=0)
        handles.append(handle)
        running.append((rank, subprocess.Popen(
            command(out, 46800 + 20 * rank, 8000 + 20 * rank, 1),
            cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
        )))
    failures = [(rank, process.wait()) for rank, process in running]
    for handle in handles:
        handle.close()
    failures = [(rank, code) for rank, code in failures if code]
    if failures:
        raise RuntimeError(f"Phase553 rank drivers failed: {failures}")
    candidates = []
    for rank in RANKS:
        summary = json.loads((BASE / f"rank{rank}" / "summary.json").read_text())
        candidates.append({
            "rank": rank,
            "successes": int(summary["successes"]),
            "trials": int(summary["trials"]),
            "errors": int(summary["errors"]),
        })
    control = candidates[0]
    alternatives = sorted(candidates[1:], key=lambda row: (-row["successes"], row["errors"], row["rank"]))
    selected = alternatives[0] if alternatives[0]["successes"] > control["successes"] else control
    selection = {
        "schema": "sparseroute-wam.rlbench-phase553-plug-rank-selection.v1",
        "selection_rule": "nonzero rank must strictly exceed contemporaneous rank0; ties retain rank0",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": candidates,
        "selected": selected,
    }
    (BASE / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2), flush=True)
    if selected["rank"] == 0:
        print("Phase554 skipped: no alternate rank strictly beat rank0", flush=True)
        return
    rank = int(selected["rank"])
    out = ROOT / "results/phase554_rlbench_plug_route_rank_heldout" / f"rank{rank}"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PHASE553_RANK"] = str(rank)
    env["PHASE553_SPLIT"] = "heldout"
    subprocess.check_call(command(out, 46900, 8100, 4), cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
