#!/usr/bin/env python3
"""Require a slide-grasp variant to beat same-run baseline on both dev halves."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
BASE = ROOT / "results/phase555_rlbench_slide_grasp_calibration"
HELDOUT = ROOT / "results/phase556_rlbench_slide_grasp_heldout"
VARIANTS = ("baseline", "handle_strict", "handle_wide_preclose", "handle_observed_pull")


def command(out: Path, port: int, display: int, parallel: int) -> list[str]:
    return [
        str(PYTHON), "-u",
        str(ROOT / "scripts/run_phase555_rlbench_slide_grasp_calibration.py"),
        "--adapter", str(ADAPTER), "--out", str(out),
        "--parallel", str(parallel), "--port-base", str(port),
        "--display-base", str(display),
    ]


def launch(variant: str, split: str, out: Path, port: int, display: int, parallel: int):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PHASE555_VARIANT"] = variant
    env["PHASE555_SPLIT"] = split
    handle = (out / "driver.log").open("wb", buffering=0)
    process = subprocess.Popen(
        command(out, port, display, parallel), cwd=ROOT, env=env,
        stdout=handle, stderr=subprocess.STDOUT,
    )
    return process, handle


def summary(out: Path) -> dict:
    data = json.loads((out / "summary.json").read_text())
    return {
        "successes": int(data["successes"]),
        "trials": int(data["trials"]),
        "errors": int(data["errors"]),
    }


def main() -> None:
    running = []
    for index, variant in enumerate(VARIANTS):
        out = BASE / variant
        process, handle = launch(
            variant, "calibration", out,
            47000 + 20 * index, 8200 + 20 * index, 1,
        )
        running.append((variant, out, process, handle))
    failures = []
    candidates = []
    for index, (variant, out, process, handle) in enumerate(running):
        code = process.wait()
        handle.close()
        if code:
            failures.append((variant, code))
        else:
            candidates.append({"variant": variant, "variant_order": index, **summary(out)})
    if failures:
        raise RuntimeError(f"Phase555 drivers failed: {failures}")
    control = candidates[0]
    alternatives = sorted(
        candidates[1:],
        key=lambda row: (-row["successes"], row["errors"], row["variant_order"]),
    )
    selected = alternatives[0] if alternatives[0]["successes"] > control["successes"] else control
    selection = {
        "schema": "sparseroute-wam.rlbench-phase555-slide-selection.v1",
        "selection_rule": "alternate must strictly exceed contemporaneous baseline; ties retain baseline",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": candidates,
        "selected": selected,
    }
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2), flush=True)
    if selected["variant"] == "baseline":
        print("Phase556 skipped: no alternate strictly beat baseline", flush=True)
        return

    heldout_running = []
    for index, variant in enumerate(("baseline", str(selected["variant"]))):
        out = HELDOUT / variant
        process, handle = launch(
            variant, "heldout", out,
            47100 + 20 * index, 8300 + 20 * index, 2,
        )
        heldout_running.append((variant, out, process, handle))
    heldout_rows = []
    for variant, out, process, handle in heldout_running:
        code = process.wait()
        handle.close()
        if code:
            raise RuntimeError(f"Phase556 driver failed: {(variant, code)}")
        heldout_rows.append({"variant": variant, **summary(out)})
    accepted = heldout_rows[1]["successes"] > heldout_rows[0]["successes"]
    confirmation = {
        "schema": "sparseroute-wam.rlbench-phase556-slide-confirmation.v1",
        "acceptance_rule": "selected alternate must strictly exceed same-run baseline",
        "results": heldout_rows,
        "accepted": accepted,
        "accepted_variant": heldout_rows[1]["variant"] if accepted else None,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    HELDOUT.mkdir(parents=True, exist_ok=True)
    (HELDOUT / "confirmation.json").write_text(json.dumps(confirmation, indent=2) + "\n")
    print(json.dumps(confirmation, indent=2), flush=True)


if __name__ == "__main__":
    main()
