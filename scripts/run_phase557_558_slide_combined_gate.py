#!/usr/bin/env python3
"""Gate combined slide grasp/pull variants on the two untouched dev halves."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
CALIBRATION = ROOT / "results/phase557_rlbench_slide_combined_calibration"
HELDOUT = ROOT / "results/phase558_rlbench_slide_combined_heldout"
VARIANTS = (
    "baseline",
    "wide_observed_pull",
    "wide_extend20",
    "wide_observed_extend20",
)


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


def run_group(base: Path, variants: tuple[str, ...], split: str, port: int, display: int):
    running = []
    for index, variant in enumerate(variants):
        out = base / variant
        process, handle = launch(
            variant, split, out, port + 20 * index, display + 20 * index,
            1 if split == "calibration" else 2,
        )
        running.append((variant, out, process, handle))
    rows = []
    for index, (variant, out, process, handle) in enumerate(running):
        code = process.wait()
        handle.close()
        if code:
            raise RuntimeError(f"driver failed: {(variant, code)}")
        rows.append({"variant": variant, "variant_order": index, **summary(out)})
    return rows


def main() -> None:
    rows = run_group(CALIBRATION, VARIANTS, "calibration", 47200, 8400)
    control = rows[0]
    alternatives = sorted(
        rows[1:], key=lambda row: (-row["successes"], row["errors"], row["variant_order"])
    )
    selected = alternatives[0] if alternatives[0]["successes"] > control["successes"] else control
    selection = {
        "schema": "sparseroute-wam.rlbench-phase557-slide-combined-selection.v1",
        "selection_rule": "alternate must strictly exceed contemporaneous baseline; ties retain baseline",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": rows,
        "selected": selected,
    }
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    (CALIBRATION / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2), flush=True)
    if selected["variant"] == "baseline":
        print("Phase558 skipped: no alternate strictly beat baseline", flush=True)
        return

    heldout_variants = ("baseline", str(selected["variant"]))
    heldout_rows = run_group(HELDOUT, heldout_variants, "heldout", 47300, 8500)
    accepted = heldout_rows[1]["successes"] > heldout_rows[0]["successes"]
    confirmation = {
        "schema": "sparseroute-wam.rlbench-phase558-slide-combined-confirmation.v1",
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
