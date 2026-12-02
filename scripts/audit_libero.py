#!/usr/bin/env python3
"""Read-only audit of official LIBERO HDF5 demonstrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object"])
    parser.add_argument("--context", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary: dict[str, object] = {
        "schema": "sparseroute-wam.libero-audit.v1",
        "dataset_root": str(args.dataset_root.resolve()),
        "context_frames": args.context,
        "horizon": args.horizon,
        "suites": {},
    }
    for suite in args.suites:
        paths = sorted((args.dataset_root / suite).glob("*.hdf5"))
        if not paths:
            raise FileNotFoundError(f"no HDF5 files for suite {suite}")
        actions: list[np.ndarray] = []
        demos = frames = windows = terminal = success = 0
        image_shapes: set[tuple[int, ...]] = set()
        for path in paths:
            if path.is_symlink():
                raise RuntimeError(f"symlink source rejected: {path}")
            with h5py.File(path, "r") as handle:
                for demo in handle["data"].values():
                    array = np.asarray(demo["actions"], dtype=np.float64)
                    if array.ndim != 2 or array.shape[1] != 7 or not np.isfinite(array).all():
                        raise RuntimeError(f"invalid actions: {path}")
                    n = len(array)
                    actions.append(array)
                    demos += 1
                    frames += n
                    windows += max(n - args.context - args.horizon + 1, 0)
                    terminal += int(np.asarray(demo["dones"]).sum())
                    success += int(np.asarray(demo["rewards"]).sum())
                    image_shapes.add(tuple(demo["obs"]["agentview_rgb"].shape[1:]))
                    image_shapes.add(tuple(demo["obs"]["eye_in_hand_rgb"].shape[1:]))
        joined = np.concatenate(actions, axis=0)
        summary["suites"][suite] = {
            "files": len(paths),
            "demos": demos,
            "frames": frames,
            "valid_windows": windows,
            "terminal_flags": terminal,
            "reward_flags": success,
            "image_shapes": sorted(map(list, image_shapes)),
            "action_min": joined.min(axis=0).tolist(),
            "action_max": joined.max(axis=0).tolist(),
            "action_mean": joined.mean(axis=0).tolist(),
            "action_std": joined.std(axis=0).tolist(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

