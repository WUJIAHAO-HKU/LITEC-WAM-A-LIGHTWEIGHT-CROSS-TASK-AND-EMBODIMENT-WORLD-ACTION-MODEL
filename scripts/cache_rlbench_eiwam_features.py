#!/usr/bin/env python3
"""Cache frozen front/wrist visual features for formal RLBench episodes."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train_eiwam_arx5 import build_backbone, load_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-frames", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def image_tensor(paths: list[Path], image_size: int) -> torch.Tensor:
    arrays = [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in paths]
    value = torch.from_numpy(np.stack(arrays).copy()).permute(0, 3, 1, 2).float().div(127.5).sub(1.0)
    if value.shape[-2:] != (image_size, image_size):
        value = F.interpolate(value, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return value


def cache_complete(path: Path, frames: int, hidden: int) -> bool:
    if not path.exists():
        return False
    try:
        value = np.load(path, mmap_mode="r")
        return value.shape == (frames, 2, hidden) and np.isfinite(value[[0, -1]]).all()
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    if args.batch_frames < 1:
        raise ValueError("--batch-frames must be positive")
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_backbone(load_torch(args.base_checkpoint)).to(device).eval()
    hidden = int(model.hidden)
    converted = args.converted_root.resolve()
    output = args.output_root.resolve()
    episodes = sorted(p for p in converted.glob("*") if (p / "metadata.json").exists())
    if args.limit is not None:
        episodes = episodes[:args.limit]
    completed = skipped = 0
    with torch.inference_mode():
        for episode in episodes:
            metadata = json.loads((episode / "metadata.json").read_text())
            if metadata.get("action_representation") != "eiwam_latent7" or metadata.get("smoke_test_representative"):
                continue
            task = str(metadata.get("task_name", ""))
            match = re.fullmatch(r"episode(\d+)", str(metadata.get("native_episode", "")))
            if not task or match is None:
                raise ValueError(f"invalid formal RLBench metadata: {episode}")
            episode_index = int(match.group(1))
            variation = int(metadata.get("variation", -1))
            if variation < 0:
                raise ValueError(f"missing RLBench variation: {episode}")
            frames = int(metadata["frames"])
            destination = output / task / f"variation_{variation}" / f"episode_{episode_index:03d}.npy"
            if cache_complete(destination, frames, hidden):
                skipped += 1
                continue
            chunks = []
            for start in range(0, frames, args.batch_frames):
                end = min(start + args.batch_frames, frames)
                indices = range(start, end)
                front = [episode / "head_images" / f"{index:06d}.png" for index in indices]
                wrist = [episode / "left_wrist_images" / f"{index:06d}.png" for index in indices]
                images = torch.cat(
                    (image_tensor(front, args.image_size), image_tensor(wrist, args.image_size)), dim=0
                ).to(device)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    features = model.visual(images)
                size = end - start
                chunks.append(torch.stack((features[:size], features[size:]), dim=1).float().cpu())
            array = torch.cat(chunks).numpy().astype(np.float16)
            if array.shape != (frames, 2, hidden) or not np.isfinite(array).all():
                raise RuntimeError(f"invalid feature cache for {episode}: {array.shape}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".npy.tmp")
            with temporary.open("wb") as handle:
                np.save(handle, array)
            os.replace(temporary, destination)
            completed += 1
            print(f"[cache] {task} episode={episode_index} frames={frames}", flush=True)
    print(json.dumps({
        "completed": completed, "skipped": skipped, "visible_episodes": len(episodes),
        "hidden": hidden, "output_root": str(output),
    }))


if __name__ == "__main__":
    main()
