#!/usr/bin/env python3
"""Compare a closed-loop initial RGB frame with held-out converted demo starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("task")
    parser.add_argument("video", type=Path)
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    reader = imageio.get_reader(args.video)
    frame = np.asarray(reader.get_data(0), dtype=np.uint8)
    reader.close()
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    results = []
    for item in payload["episodes"]:
        if item["task"] != args.task or item["split"] not in args.splits:
            continue
        path = Path(payload["converted_root"]) / item["relative_path"] / "head_images/000000.png"
        source = np.asarray(Image.open(path).convert("RGB").resize(
            (frame.shape[1], frame.shape[0]), resampling
        ), dtype=np.uint8)
        difference = np.abs(frame.astype(np.int16) - source.astype(np.int16))
        results.append({
            "episode_index": int(item["episode_index"]),
            "mean_absolute_rgb_difference": float(difference.mean()),
            "p95_absolute_rgb_difference": float(np.quantile(difference, 0.95)),
            "source_shape": list(source.shape),
            "video_shape": list(frame.shape),
        })
    results.sort(key=lambda row: row["mean_absolute_rgb_difference"])
    print(json.dumps(results[:args.top], indent=2))


if __name__ == "__main__":
    main()
