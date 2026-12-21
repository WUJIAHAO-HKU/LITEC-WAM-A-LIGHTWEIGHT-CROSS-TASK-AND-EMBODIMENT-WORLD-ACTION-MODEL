#!/usr/bin/env python3
"""Cache tiny coordinate-preserving RGB grids for RLBench spatial control."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--task", action="append", default=[],
                        help="Only cache these task names; repeat for multiple tasks.")
    parser.add_argument("--episode-min-index", type=int, default=None)
    parser.add_argument("--episode-max-index", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def cache_complete(path: Path, frames: int, grid_size: int) -> bool:
    if not path.exists():
        return False
    try:
        value = np.load(path, mmap_mode="r")
        return value.shape == (frames, 2, 3, grid_size, grid_size) and value.dtype == np.uint8
    except Exception:
        return False


def resize_rgb(path: Path, image_size: int, grid_size: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    image = Image.open(path).convert("RGB").resize((image_size, image_size), resampling)
    image = image.resize((grid_size, grid_size), resampling)
    return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)


def main() -> None:
    args = parse_args()
    if args.grid_size < 2:
        raise ValueError("--grid-size must be at least 2")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard index must be in [0, num_shards)")
    converted = args.converted_root.resolve()
    output = args.output_root.resolve()
    episodes = sorted(path for path in converted.glob("*") if (path / "metadata.json").exists())
    visible_episodes = len(episodes)
    episodes = episodes[args.shard_index :: args.num_shards]
    if args.limit is not None:
        episodes = episodes[: args.limit]
    completed = skipped = 0
    for episode in episodes:
        metadata = json.loads((episode / "metadata.json").read_text())
        if metadata.get("action_representation") != "eiwam_latent7" or metadata.get("smoke_test_representative"):
            continue
        task = str(metadata.get("task_name", ""))
        if args.task and task not in args.task:
            continue
        match = re.fullmatch(r"episode(\d+)", str(metadata.get("native_episode", "")))
        variation = int(metadata.get("variation", -1))
        if not task or match is None or variation < 0:
            raise ValueError(f"invalid formal RLBench metadata: {episode}")
        episode_index = int(match.group(1))
        if ((args.episode_min_index is not None
             and episode_index < args.episode_min_index)
                or (args.episode_max_index is not None
                    and episode_index > args.episode_max_index)):
            continue
        frames = int(metadata["frames"])
        destination = (
            output / task / f"variation_{variation}" / f"episode_{episode_index:03d}.npy"
        )
        if cache_complete(destination, frames, args.grid_size):
            skipped += 1
            continue
        values = []
        for index in range(frames):
            front = resize_rgb(
                episode / "head_images" / f"{index:06d}.png", args.image_size, args.grid_size
            )
            wrist = resize_rgb(
                episode / "left_wrist_images" / f"{index:06d}.png", args.image_size, args.grid_size
            )
            values.append(np.stack((front, wrist), axis=0))
        array = np.stack(values, axis=0)
        expected = (frames, 2, 3, args.grid_size, args.grid_size)
        if array.shape != expected or array.dtype != np.uint8:
            raise RuntimeError(f"invalid spatial cache for {episode}: {array.shape}/{array.dtype}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npy.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, array)
        os.replace(temporary, destination)
        completed += 1
        print(f"[spatial-cache] {task} v{variation} episode={episode_index} frames={frames}", flush=True)
    print(json.dumps({
        "completed": completed,
        "skipped": skipped,
        "visible_episodes": visible_episodes,
        "selected_episodes": len(episodes),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "grid_size": args.grid_size,
        "image_size": args.image_size,
        "task_filter": args.task,
        "episode_index_range": [args.episode_min_index, args.episode_max_index],
        "output_root": str(output),
    }))


if __name__ == "__main__":
    main()
