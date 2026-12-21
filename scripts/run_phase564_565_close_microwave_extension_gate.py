#!/usr/bin/env python3
"""Two-half contemporaneous gate for close_microwave terminal extension."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
CALIBRATION = ROOT / "results/phase564_rlbench_close_microwave_extension_calibration"
HELDOUT = ROOT / "results/phase565_rlbench_close_microwave_extension_heldout"
VARIANTS = ("baseline", "extend10", "extend20", "extend30")


def launch(variant: str, split: str, out: Path, port: int, display: int, parallel: int):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PHASE564_VARIANT"] = variant
    env["PHASE564_SPLIT"] = split
    handle = (out / "driver.log").open("wb", buffering=0)
    process = subprocess.Popen(
        [
            str(PYTHON), "-u",
            str(ROOT / "scripts/run_phase564_rlbench_close_microwave_extension_calibration.py"),
            "--adapter", str(ADAPTER), "--out", str(out),
            "--parallel", str(parallel), "--port-base", str(port),
            "--display-base", str(display),
        ],
        cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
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
    rows = run_group(CALIBRATION, VARIANTS, "calibration", 48000, 9200)
    control = rows[0]
    alternatives = sorted(
        rows[1:],
        key=lambda row: (-row["successes"], row["errors"], row["variant_order"]),
    )
    selected = alternatives[0] if alternatives[0]["successes"] > control["successes"] else control
    selection = {
        "schema": "sparseroute-wam.rlbench-phase564-close-microwave-extension-selection.v1",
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
        print("Phase565 skipped: no alternate strictly beat baseline", flush=True)
        return
    heldout = run_group(
        HELDOUT, ("baseline", str(selected["variant"])),
        "heldout", 48100, 9300,
    )
    accepted = heldout[1]["successes"] > heldout[0]["successes"]
    confirmation = {
        "schema": "sparseroute-wam.rlbench-phase565-close-microwave-extension-confirmation.v1",
        "acceptance_rule": "selected alternate must strictly exceed same-run baseline",
        "results": heldout,
        "accepted": accepted,
        "accepted_variant": heldout[1]["variant"] if accepted else None,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    HELDOUT.mkdir(parents=True, exist_ok=True)
    (HELDOUT / "confirmation.json").write_text(json.dumps(confirmation, indent=2) + "\n")
    print(json.dumps(confirmation, indent=2), flush=True)


if __name__ == "__main__":
    main()
