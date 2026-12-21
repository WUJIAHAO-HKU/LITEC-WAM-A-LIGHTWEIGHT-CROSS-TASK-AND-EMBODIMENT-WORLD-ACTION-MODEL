#!/usr/bin/env python3
"""Sequentially decode ARX5 videos once and cache frozen WAM features."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from train_eiwam_arx5 import build_backbone, file_sha256, load_torch


CAMERAS = ("cam_global", "cam_arm", "cam_side")


@torch.no_grad()
def encode_video(
    path: Path,
    destination: np.memmap,
    camera_index: int,
    model,
    device: torch.device,
    batch_size: int,
    image_size: int,
    frame_interval: int,
) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    frames = []
    written = 0

    def flush() -> None:
        nonlocal frames, written
        if not frames:
            return
        array = np.stack(frames)
        tensor = torch.from_numpy(array).to(device, non_blocking=True)
        tensor = tensor.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            feature = model.visual(tensor)
        count = feature.shape[0]
        destination[written : written + count, camera_index] = (
            feature.float().cpu().numpy().astype(np.float16)
        )
        written += count
        frames = []

    source_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if source_index % frame_interval:
            source_index += 1
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.shape[:2] != (image_size, image_size):
            frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        if len(frames) >= batch_size:
            flush()
        source_index += 1
    flush()
    capture.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    # The remote training container has a much smaller CPU allocation than the host
    # CPU count exposed by nproc.  Prevent OpenCV/Torch from creating hundreds
    # of runnable threads in every cache shard.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = Path(payload["dataset_root"])
    selected_tasks = set(payload["tasks"] if args.tasks is None else args.tasks)
    selected_splits = set(args.splits)
    episodes = [
        item
        for item in payload["episodes"]
        if item["task"] in selected_tasks and item["split"] in selected_splits
    ]
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    episodes = [
        item for index, item in enumerate(episodes)
        if index % args.num_shards == args.shard_index
    ]
    if not episodes:
        raise ValueError("no episodes selected for feature caching")

    checkpoint = load_torch(args.base_checkpoint)
    model = build_backbone(checkpoint)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    hidden = int(model.hidden)
    frame_interval = int(payload["temporal_contract"]["frame_interval"])
    args.output_root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": "sparseroute-wam.arx5-frozen-visual-cache.v1",
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "manifest": str(args.manifest.resolve()),
        "hidden": hidden,
        "dtype": "float16",
        "view_order": list(CAMERAS),
        "image_size": args.image_size,
        "frame_interval": frame_interval,
    }
    metadata_temporary = args.output_root / f"cache_meta.{os.getpid()}.tmp"
    metadata_temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(metadata_temporary, args.output_root / "cache_meta.json")

    started = time.perf_counter()
    completed = 0
    skipped = 0
    frames_total = 0
    for index, item in enumerate(episodes, 1):
        source = root / item["relative_path"]
        destination = args.output_root / item["task"] / f"{item['episode_name']}.npy"
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_frames = int(item["frames"])
        expected_cached_frames = (
            expected_frames + frame_interval - 1
        ) // frame_interval
        if destination.is_file():
            existing = np.load(destination, mmap_mode="r")
            if existing.shape == (expected_cached_frames, 3, hidden) and existing.dtype == np.float16:
                skipped += 1
                continue
        temporary = destination.with_suffix(".tmp.npy")
        mmap = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float16,
            shape=(expected_cached_frames, 3, hidden),
        )
        for camera_index, camera in enumerate(CAMERAS):
            count = encode_video(
                source / "videos" / f"{camera}_rgb.mp4",
                mmap,
                camera_index,
                model,
                device,
                args.batch_size,
                args.image_size,
                frame_interval,
            )
            if count != expected_cached_frames:
                raise ValueError(
                    f"video frame mismatch {source} {camera}: "
                    f"{count} != {expected_cached_frames}"
                )
        mmap.flush()
        del mmap
        os.replace(temporary, destination)
        completed += 1
        frames_total += expected_cached_frames
        if index == 1 or index % 20 == 0 or index == len(episodes):
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "episode": index,
                        "total": len(episodes),
                        "completed": completed,
                        "skipped": skipped,
                        "source_frames": frames_total,
                        "elapsed_seconds": elapsed,
                        "source_frames_per_second": frames_total / max(elapsed, 1e-6),
                    }
                ),
                flush=True,
            )

    print(
        json.dumps(
            {
                "output_root": str(args.output_root.resolve()),
                "episodes": len(episodes),
                "completed": completed,
                "skipped": skipped,
                "source_frames": frames_total,
                "wall_seconds": time.perf_counter() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
