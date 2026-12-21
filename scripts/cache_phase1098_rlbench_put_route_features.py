#!/usr/bin/env python3
"""Cache frozen dual-view features for train/selection Put route episodes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


TASK = "put_umbrella_in_umbrella_stand"


def encode(model, images: np.ndarray, device: torch.device, batch: int) -> torch.Tensor:
    chunks = []
    for start in range(0, len(images), batch):
        value = (
            torch.from_numpy(np.asarray(images[start : start + batch], np.uint8).copy())
            .permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        )
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            chunks.append(model.visual(value).float().cpu())
    return torch.cat(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from train_eiwam_arx5 import build_backbone, load_torch

    manifest = json.loads(args.manifest.read_text())
    contract = manifest["offline_split_contract"]
    if contract.get("official_validation_used") or contract.get("sealed_test_used"):
        raise RuntimeError("route feature cache requires train-only data")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(load_torch(Path(manifest["base_checkpoint"]))).to(device).eval()
    rows = [
        row for row in manifest["episodes"]
        if row["task"] == TASK and row["split"] in {"train", "val"}
    ]
    completed = skipped = 0
    for row in rows:
        episode_index = int(row["episode_index"])
        variation = int(row["variation"])
        source = args.route_root / TASK / f"variation{variation}" / f"episode{episode_index}.npz"
        destination = args.output_root / TASK / f"variation_{variation}" / f"episode_{episode_index:03d}.npy"
        with np.load(source, allow_pickle=False) as payload:
            front = np.asarray(payload["front_rgb"], np.uint8)
            wrist = np.asarray(payload["wrist_rgb"], np.uint8)
        if destination.exists():
            cached = np.load(destination, mmap_mode="r")
            if cached.shape[:2] == (len(front), 2):
                skipped += 1
                continue
        features = torch.stack(
            (encode(model, front, device, args.batch), encode(model, wrist, device, args.batch)),
            dim=1,
        ).numpy().astype(np.float16)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npy.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, features)
        os.replace(temporary, destination)
        completed += 1
        print(f"[phase1098-cache] split={row['split']} episode={episode_index} frames={len(front)}", flush=True)
    print(json.dumps({
        "schema": "sparseroute-wam.phase1098-put-route-feature-cache.v1",
        "completed": completed,
        "skipped": skipped,
        "episodes": len(rows),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    }))


if __name__ == "__main__":
    main()
