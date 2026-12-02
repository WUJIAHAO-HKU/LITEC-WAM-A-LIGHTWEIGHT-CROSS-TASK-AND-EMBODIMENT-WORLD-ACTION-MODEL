#!/usr/bin/env python3
"""Select PlugCharger seating on 72--75, then confirm once on 76--79."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASE = ROOT / "results/phase551_rlbench_plug_seating_calibration"
VARIANTS = (
    "extension2_dwell8",
    "extension4_dwell8",
    "wiggle1_dwell12",
    "extension2_wiggle1_dwell12",
)


def command(out: Path, port: int, display: int, parallel: int) -> list[str]:
    return [
        str(PYTHON), "-u",
        str(ROOT / "scripts/run_phase551_rlbench_plug_seating_calibration.py"),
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
    for index, variant in enumerate(VARIANTS):
        out = BASE / variant
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PHASE551_VARIANT"] = variant
        env["PHASE551_SPLIT"] = "calibration"
        handle = (out / "driver.log").open("wb", buffering=0)
        handles.append(handle)
        running.append((variant, subprocess.Popen(
            command(out, 46600 + 20 * index, 7800 + 20 * index, 1),
            cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
        )))
    failures = [(v, p.wait()) for v, p in running]
    for handle in handles:
        handle.close()
    failures = [(v, c) for v, c in failures if c]
    if failures:
        raise RuntimeError(f"Phase551 calibration drivers failed: {failures}")
    candidates = []
    for index, variant in enumerate(VARIANTS):
        summary = json.loads((BASE / variant / "summary.json").read_text())
        candidates.append({
            "variant": variant,
            "variant_order": index,
            "successes": int(summary["successes"]),
            "trials": int(summary["trials"]),
            "errors": int(summary["errors"]),
        })
    selected = min(
        candidates,
        key=lambda row: (-row["successes"], row["errors"], row["variant_order"]),
    )
    selection = {
        "schema": "sparseroute-wam.rlbench-phase551-plug-seating-selection.v1",
        "selection_rule": "max successes, min errors, then fixed simplest order",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": candidates,
        "selected": selected,
    }
    (BASE / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2), flush=True)
    if selected["successes"] < 1:
        print("Phase552 skipped: no seating variant exceeded 0/4", flush=True)
        return
    variant = str(selected["variant"])
    out = ROOT / "results/phase552_rlbench_plug_seating_heldout" / variant
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PHASE551_VARIANT"] = variant
    env["PHASE551_SPLIT"] = "heldout"
    subprocess.check_call(
        command(out, 46700, 7900, 4), cwd=ROOT, env=env
    )


if __name__ == "__main__":
    main()
