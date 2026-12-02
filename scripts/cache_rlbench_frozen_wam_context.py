#!/usr/bin/env python3
"""Cache exact frozen EI-WAM context for split-safe PointRoute episodes.

This cache is a deterministic training accelerator. At deployment the same
frozen model encodes live RGB/state context; no cached trajectory is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchNormalizer
from train_eiwam_rlbench import load_torch


def episode_images(source: Path, frames: int) -> tuple[np.ndarray, np.ndarray]:
    if source.is_file() and source.suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            front = np.asarray(data["front_rgb"], np.uint8)
            wrist = np.asarray(data["wrist_rgb"], np.uint8)
    elif source.is_dir():
        def load(folder: str) -> np.ndarray:
            paths = [source / folder / f"{index:06d}.png"
                     for index in range(frames)]
            if not all(path.is_file() for path in paths):
                raise FileNotFoundError(f"incomplete {folder} sequence: {source}")
            return np.stack([np.asarray(Image.open(path).convert("RGB"), np.uint8)
                             for path in paths])
        front, wrist = load("head_images"), load("left_wrist_images")
    else:
        raise ValueError(f"unsupported episode image source: {source}")
    expected = (frames, 64, 64, 3)
    if front.shape != expected or wrist.shape != expected:
        raise ValueError(f"episode image shape mismatch: {source}")
    return front, wrist


def resized_grid(images: np.ndarray, size: int) -> torch.Tensor:
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    array = np.stack([
        np.asarray(Image.fromarray(frame).resize((size, size), resampling), np.uint8)
        for frame in images
    ])
    return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()


@torch.inference_mode()
def encode_episode(model, front: np.ndarray, wrist: np.ndarray,
                   states: np.ndarray, task_index: int,
                   normalizer: RLBenchNormalizer, batch_size: int,
                   verify_live_parity: bool = False,
                   feature_kind: str = "context") -> np.ndarray:
    device = next(model.parameters()).device
    frames = len(front)
    # Visual tokens are encoded once per frame, then reused across five-frame
    # temporal windows. This is algebraically identical in eval mode.
    view_features = []
    for images in (front, wrist):
        parts = []
        for start in range(0, frames, batch_size):
            tensor = (torch.from_numpy(images[start:start + batch_size].copy())
                      .permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device))
            parts.append(model.backbone.visual(tensor).float())
        view_features.append(torch.cat(parts))
    views = torch.stack(view_features, dim=1)
    spatial = {}
    for size in (model.spatial_grid_size, model.highres_query_grid_size):
        if size:
            spatial[size] = torch.stack((resized_grid(front, size),
                                         resized_grid(wrist, size)), dim=1).to(device)
    normalized_states = torch.from_numpy(
        normalizer.normalize_states(states.copy()).astype(np.float32)
    ).to(device)
    contexts = []
    for start in range(0, frames, batch_size):
        steps = np.arange(start, min(start + batch_size, frames))
        indices = np.maximum(steps[:, None] - np.arange(4, -1, -1)[None, :], 0)
        indices[:, 0] = 0  # persistent initial frame in deployed checkpoint
        indices = torch.as_tensor(indices, dtype=torch.long, device=device)
        batch = {
            "context_visual": views[indices],
            "robot_state": normalized_states[indices],
            "task_index": torch.full((len(steps),), task_index,
                                     dtype=torch.long, device=device),
        }
        if model.spatial_grid_size:
            batch["context_spatial"] = (
                spatial[model.spatial_grid_size][indices].float().div(127.5).sub(1)
            )
        if model.highres_query_grid_size:
            batch["context_highres_spatial"] = (
                spatial[model.highres_query_grid_size][indices].float().div(127.5).sub(1)
            )
        encoded = model.encode_rlbench_context(batch).float()
        if start == 0 and verify_live_parity:
            raw = dict(batch)
            raw.pop("context_visual")
            for key, images in (("context_rgb", front), ("context_wrist", wrist)):
                raw[key] = (torch.from_numpy(images[indices.cpu().numpy()].copy())
                            .permute(0, 1, 4, 2, 3).float().div(127.5).sub(1).to(device))
            exact = model.encode_rlbench_context(raw).float()
            maximum = float((exact - encoded).abs().max())
            print(json.dumps({"cached_live_context_max_abs_diff": maximum}), flush=True)
            if maximum > 3e-4:
                raise ValueError(f"cached and live WAM contexts differ: {maximum}")
        if feature_kind == "anchor_dynamics_mean":
            anchor = model._anchor_latent(encoded, batch["task_index"],
                                          task_action_scale=1.0)
            future = model.predict_rlbench_world(encoded, anchor)["future_latent"]
            encoded = encoded + future.mean(dim=1)
        contexts.append(encoded.cpu())
    return torch.cat(contexts).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-episodes", type=int, default=0)
    parser.add_argument("--feature-kind", choices=("context", "anchor_dynamics_mean"),
                        default="context")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit_episodes < 0:
        parser.error("batch size must be positive and episode limit nonnegative")
    source = json.loads(args.source.read_text())
    if (source.get("schema") != "sparseroute-wam.rlbench-point-route-teacher-recovery-trainonly.v2"
            or source.get("official_validation_used") is not False
            or source.get("sealed_test_used") is not False):
        raise ValueError("context cache requires split-safe source")
    adapter = load_torch(args.adapter)
    manifest = json.loads(Path(adapter["manifest"]).read_text())
    if not manifest.get("persistent_initial_frame") or int(
        manifest["temporal_contract"]["frame_interval"]
    ) != 1 or int(manifest["temporal_contract"]["context_frames"]) != 5:
        raise ValueError("frozen WAM temporal contract changed")
    normalizer = RLBenchNormalizer.from_dict(manifest["normalization"]["train"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = policy(args.base_checkpoint, adapter, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    point_root = Path(source["point_cache_root"])
    rows = source["mappings"]
    if args.limit_episodes:
        rows = rows[:args.limit_episodes]
    args.output_root.mkdir(parents=True, exist_ok=True)
    completed = 0
    live_parity_checked = False
    for row in rows:
        task = str(row["task"])
        variation = int(row.get("variation", 0 if task == "pick_and_lift" else 1))
        stem = f"episode{int(row['new_index'])}"
        folder = Path(task) / f"variation{variation}"
        destination = args.output_root / folder / f"{stem}.context.npy"
        state_path = point_root / folder / f"{stem}.states.npy"
        states = np.asarray(np.load(state_path, mmap_mode="r"), np.float32)
        if destination.is_file():
            cached = np.load(destination, mmap_mode="r")
            if cached.shape != (len(states), model.hidden):
                raise ValueError(f"stale context cache: {destination}")
            completed += 1
            continue
        front, wrist = episode_images(Path(row["source"]), len(states))
        contexts = encode_episode(model, front, wrist, states,
                                  adapter["tasks"].index(task), normalizer,
                                  args.batch_size,
                                  verify_live_parity=not live_parity_checked,
                                  feature_kind=args.feature_kind)
        live_parity_checked = True
        if contexts.shape != (len(states), model.hidden) or not np.isfinite(contexts).all():
            raise ValueError(f"invalid encoded WAM context: {row['source']}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, contexts.astype(np.float16))
        completed += 1
        if completed % 10 == 0 or completed == len(rows):
            print(json.dumps({"episodes": completed, "total": len(rows),
                              "task": task, "last": stem}), flush=True)
    print(json.dumps({"complete": completed == len(source["mappings"]),
                      "episodes": completed, "hidden": model.hidden,
                      "feature_kind": args.feature_kind,
                      "official_validation_used": False,
                      "sealed_test_used": False}), flush=True)


if __name__ == "__main__":
    main()
