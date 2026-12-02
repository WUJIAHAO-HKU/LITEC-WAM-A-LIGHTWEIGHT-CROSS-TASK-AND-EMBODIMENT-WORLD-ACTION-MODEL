#!/usr/bin/env python3
"""Locate the first observation/action divergence in two RLBench rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def indexed(root: Path) -> dict[int, Path]:
    return {int(path.stem.rsplit("step", 1)[1]): path
            for path in root.glob("*_step*.npz")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    left, right = indexed(args.left), indexed(args.right)
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError("no common diagnostic steps")
    first = {}
    maxima = {}
    keys = ("front_rgb", "wrist_rgb", "point_features", "state",
            "model_output", "attention", "landmarks")
    for step in common:
        with np.load(left[step]) as a, np.load(right[step]) as b:
            for key in keys:
                if key not in a or key not in b:
                    raise ValueError(f"missing {key} at step {step}")
                difference = float(np.max(np.abs(
                    np.asarray(a[key], np.float32) - np.asarray(b[key], np.float32)
                )))
                maxima[key] = max(maxima.get(key, 0.0), difference)
                if difference and key not in first:
                    first[key] = {"step": step, "max_abs_diff": difference}
    print(json.dumps({"common_steps": len(common), "first_nonzero": first,
                      "maximum_abs_differences": maxima}, indent=2))


if __name__ == "__main__":
    main()
