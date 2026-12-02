#!/usr/bin/env python3
"""Replace pixel-identical converted RLBench PNG copies with hard links."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


CAMERA_TO_FOLDER = {
    "left_shoulder": "left_shoulder_rgb",
    "right_shoulder": "right_shoulder_rgb",
    "overhead": "overhead_rgb",
    "wrist": "wrist_rgb",
    "front": "front_rgb",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def pixels_equal(left: Path, right: Path) -> bool:
    with Image.open(left) as a, Image.open(right) as b:
        return np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))


def main() -> None:
    args = parse_args()
    root = args.converted_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    episodes = sorted(path for path in root.iterdir() if (path / "metadata.json").is_file())
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        episodes = episodes[: args.limit]

    inspected = linked = already_linked = mismatched = missing = 0
    reclaimable_bytes = 0
    devices: set[int] = set()
    for episode in episodes:
        metadata = json.loads((episode / "metadata.json").read_text())
        source_episode = metadata.get("source_episode_dir")
        camera_sources = metadata.get("camera_sources", {})
        if not source_episode or not isinstance(camera_sources, dict):
            missing += 1
            continue
        source_episode = Path(source_episode).resolve()
        for converted_folder, camera in camera_sources.items():
            native_name = CAMERA_TO_FOLDER.get(str(camera))
            if native_name is None:
                missing += 1
                continue
            source_folder = source_episode / native_name
            destination_folder = episode / str(converted_folder)
            for destination in sorted(destination_folder.glob("*.png")):
                try:
                    index = int(destination.stem)
                except ValueError:
                    missing += 1
                    continue
                source = source_folder / f"{index}.png"
                if not source.is_file():
                    missing += 1
                    continue
                inspected += 1
                source_stat = source.stat()
                destination_stat = destination.stat()
                devices.update((source_stat.st_dev, destination_stat.st_dev))
                if source_stat.st_ino == destination_stat.st_ino:
                    already_linked += 1
                    continue
                if source_stat.st_dev != destination_stat.st_dev:
                    raise RuntimeError(f"hard-link source and destination differ by device: {source} -> {destination}")
                if not pixels_equal(source, destination):
                    mismatched += 1
                    continue
                reclaimable_bytes += destination_stat.st_blocks * 512
                if args.apply:
                    temporary = destination.with_suffix(destination.suffix + f".link-{os.getpid()}")
                    if temporary.exists():
                        temporary.unlink()
                    os.link(source, temporary)
                    os.replace(temporary, destination)
                    linked += 1
    payload = {
        "schema": "sparseroute-wam.rlbench-image-dedup.v1",
        "mode": "apply" if args.apply else "dry-run",
        "episodes": len(episodes),
        "inspected_images": inspected,
        "new_links": linked,
        "already_linked": already_linked,
        "pixel_mismatches": mismatched,
        "missing_mappings": missing,
        "reclaimable_bytes": reclaimable_bytes,
        "devices": sorted(devices),
    }
    print(json.dumps(payload, indent=2))
    if mismatched or missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
