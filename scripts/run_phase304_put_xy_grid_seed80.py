#!/usr/bin/env python3
"""Run a bounded 3x3 PutUmbrella XY compensation search on seed 730080."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase304_rlbench_put_xy_grid_seed80"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
X_VALUES = (-0.055, -0.040815, -0.027)
Y_VALUES = (-0.043, -0.028306, -0.013)
Z_VALUE = -0.073352


def main() -> None:
    processes: list[tuple[str, subprocess.Popen, object]] = []
    for index, (x_value, y_value) in enumerate(
        (pair for x in X_VALUES for pair in ((x, y) for y in Y_VALUES))
    ):
        label = f"x{x_value:+.6f}_y{y_value:+.6f}".replace("+", "p").replace("-", "m")
        shard = OUT / label
        shard.mkdir(parents=True, exist_ok=True)
        handle = (shard / "grid_worker.log").open("wb", buffering=0)
        environment = dict(os.environ)
        environment.update({
            "EIWAM_GRID_LABEL": label,
            "EIWAM_COMP_X": str(x_value),
            "EIWAM_COMP_Y": str(y_value),
            "EIWAM_COMP_Z": str(Z_VALUE),
            "EIWAM_GRID_PORT": str(18600 + index),
            "EIWAM_GRID_DISPLAY": str(1820 + index),
        })
        process = subprocess.Popen(
            [str(PYTHON), "-u", str(ROOT / "scripts/run_phase304_put_xy_grid_worker.py")],
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append((label, process, handle))

    exit_codes = {}
    for label, process, handle in processes:
        exit_codes[label] = process.wait()
        handle.close()

    rows = []
    for label, _, _ in processes:
        summary_path = OUT / label / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
        rows.append({
            "label": label,
            "exit_code": exit_codes[label],
            "success": bool(summary and summary.get("successes", 0) == 1),
        })
    result = {
        "schema": "sparseroute-wam.rlbench-phase304-put-xy-grid-trainheldout.v1",
        "selection_split": "trainheldout",
        "rollout_seed": 730080,
        "validation_used": False,
        "sealed_test_used": False,
        "rows": rows,
    }
    (OUT / "grid_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
