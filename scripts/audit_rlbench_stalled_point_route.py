#!/usr/bin/env python3
"""Compare successive saved PointRoute diagnostics for a no-motion plateau."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*.npz")
    args = parser.parse_args()
    paths = sorted(args.diagnostic_dir.glob(args.pattern))
    if len(paths) < 2:
        raise ValueError("need at least two diagnostic snapshots")
    fields = ("front_rgb", "wrist_rgb", "point_features", "state",
              "model_output", "attention", "landmarks")
    rows = []
    previous = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            current = {key: np.asarray(data[key]).copy() for key in fields}
            step = int(data["step"])
        if previous is not None:
            max_abs = {key: float(np.max(np.abs(
                current[key].astype(np.float64)
                - previous[key].astype(np.float64)))) for key in fields}
            rows.append({"from_step": previous_step, "to_step": step,
                         "max_abs": max_abs})
        previous, previous_step = current, step
    print(json.dumps({"schema": "sparseroute-wam.stalled-point-route-audit.v1",
                      "snapshots": len(paths), "comparisons": rows}, indent=2))


if __name__ == "__main__":
    main()
