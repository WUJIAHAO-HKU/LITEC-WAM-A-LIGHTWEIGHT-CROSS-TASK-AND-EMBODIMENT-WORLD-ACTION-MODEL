#!/usr/bin/env python3
"""Run Phase547 variants and advance one locked winner to Phase548."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = (
    ROOT
    / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)
VARIANTS = (
    "visual_release",
    "visual_direct_tip",
    "visual_carry_tip",
    "visual_direct_carry",
)
BASE = ROOT / "results/phase547_rlbench_put_release_calibration"


def command(variant: str, split: str, out: Path, index: int) -> list[str]:
    port_base = 46400 + 20 * index
    display_base = 7640 + 20 * index
    return [
        str(PYTHON),
        "-u",
        str(ROOT / "scripts/run_phase547_rlbench_put_release_calibration.py"),
        "--adapter", str(ADAPTER),
        "--out", str(out),
        "--parallel", "4",
        "--port-base", str(port_base),
        "--display-base", str(display_base),
    ]


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    running = []
    handles = []
    for index, variant in enumerate(VARIANTS):
        out = BASE / variant
        out.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ)
        environment["PHASE547_VARIANT"] = variant
        environment["PHASE547_SPLIT"] = "calibration"
        handle = (out / "driver.log").open("wb", buffering=0)
        handles.append(handle)
        running.append((variant, subprocess.Popen(
            command(variant, "calibration", out, index),
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )))
    failures = []
    for variant, process in running:
        code = process.wait()
        if code:
            failures.append((variant, code))
    for handle in handles:
        handle.close()
    if failures:
        raise RuntimeError(f"Phase547 calibration drivers failed: {failures}")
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
        "schema": "sparseroute-wam.rlbench-phase547-put-release-selection.v1",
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
        print("Phase548 skipped: no Phase547 variant exceeded the 0/4 baseline", flush=True)
        return
    variant = str(selected["variant"])
    out = ROOT / "results/phase548_rlbench_put_release_heldout" / variant
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE547_VARIANT"] = variant
    environment["PHASE547_SPLIT"] = "heldout"
    subprocess.check_call(
        command(variant, "heldout", out, 0),
        cwd=ROOT,
        env=environment,
    )


if __name__ == "__main__":
    main()
