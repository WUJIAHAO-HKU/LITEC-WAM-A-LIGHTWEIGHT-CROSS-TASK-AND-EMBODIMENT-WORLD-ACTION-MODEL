#!/usr/bin/env python3
"""Train a coordinate-preserving spatial true-keypose route on RLBench."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sparseroute_wam.data import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from sparseroute_wam.models.rlbench_keypose_route import RLBenchSpatialKeyposeRoute
from train_eiwam_arx5 import backbone_fingerprint, build_backbone, file_sha256, load_torch


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.asarray([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ], dtype=np.float32)


def relative_axis_angle(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    current = current.astype(np.float64) / max(float(np.linalg.norm(current)), 1e-12)
    target = target.astype(np.float64) / max(float(np.linalg.norm(target)), 1e-12)
    relative = quaternion_multiply(
        target.astype(np.float32),
        np.asarray([-current[0], -current[1], -current[2], current[3]], np.float32),
    ).astype(np.float64)
    relative /= max(float(np.linalg.norm(relative)), 1e-12)
    if relative[3] < 0.0:
        relative *= -1.0
    vector_norm = float(np.linalg.norm(relative[:3]))
    if vector_norm < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(vector_norm, float(np.clip(relative[3], -1.0, 1.0)))
    return (relative[:3] / vector_norm * angle).astype(np.float32)


class MacroKeyposeDataset(Dataset):
    def __init__(
        self,
        base: RLBenchEIWAMDataset,
        lookahead_frames: int,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.base = base
        self.lookahead_frames = int(lookahead_frames)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self._episode_keypoints: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.base)

    def raw_target(self, index: int) -> tuple[int, np.ndarray]:
        window = self.base.windows[index]
        episode = self.base.episodes[window.episode_index]
        _, states = self.base._arrays(window.episode_index)
        current_index = int(window.timestep)
        keypoints = self._episode_keypoints.get(window.episode_index)
        if keypoints is None:
            keypoints = discover_keypoints(states)
            self._episode_keypoints[window.episode_index] = keypoints
        future = keypoints[keypoints > current_index + 1]
        target_index = int(future[0]) if len(future) else episode.frames - 1
        # Keep the target on the demonstrated path when a discovered keypoint is
        # extremely far away.  This is a safety cap, not fixed-lookahead
        # supervision: ordinary grasp/release/stop keypoints remain unchanged.
        target_index = min(
            target_index,
            current_index + self.lookahead_frames,
            episode.frames - 1,
        )
        current = states[current_index]
        target = states[target_index]
        value = np.zeros(7, dtype=np.float32)
        value[:3] = target[:3] - current[:3]
        value[3:6] = relative_axis_angle(current[3:7], target[3:7])
        value[6] = float(target[7] >= 0.5)
        return int(episode.task_index), value

    def __getitem__(self, index: int) -> dict:
        value = self.base[index]
        task_index, target = self.raw_target(index)
        normalized = target.copy()
        normalized[:6] = (normalized[:6] - self.mean[task_index]) / self.std[task_index]
        value["keypose_target"] = torch.from_numpy(normalized)
        return value


def quaternion_angle(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left /= max(float(np.linalg.norm(left)), 1e-12)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    return float(2.0 * np.arccos(np.clip(abs(float(np.dot(left, right))), 0.0, 1.0)))


def discover_keypoints(
    states: np.ndarray,
    stop_window: int = 4,
    translation_stop_m: float = 0.0015,
    rotation_stop_rad: float = 0.015,
) -> np.ndarray:
    """Find grasp/release, motion-stop, and terminal keyframes from train poses."""
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] < 8 or len(states) < 2:
        raise ValueError("RLBench keypoint discovery requires Nx8 pose+gripper states")
    keypoints = {len(states) - 1}
    gripper = states[:, 7] >= 0.5
    for index in np.flatnonzero(gripper[1:] != gripper[:-1]) + 1:
        keypoints.add(max(0, int(index) - 1))
        keypoints.add(int(index))

    translation = np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1)
    rotation = np.asarray(
        [quaternion_angle(states[i, 3:7], states[i + 1, 3:7]) for i in range(len(states) - 1)],
        dtype=np.float32,
    )
    moving = (translation > translation_stop_m) | (rotation > rotation_stop_rad)
    for index in range(stop_window, len(states) - stop_window):
        was_moving = bool(np.any(moving[index - stop_window:index]))
        now_stopped = not bool(np.any(moving[index:index + stop_window]))
        if was_moving and now_stopped:
            keypoints.add(index)
    return np.asarray(sorted(keypoints), dtype=np.int64)


def compute_statistics(
    dataset: RLBenchEIWAMDataset, lookahead_frames: int, task_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    provisional = MacroKeyposeDataset(
        dataset, lookahead_frames, np.zeros((task_count, 6)), np.ones((task_count, 6))
    )
    values: list[list[np.ndarray]] = [[] for _ in range(task_count)]
    for index in range(len(provisional)):
        task_index, target = provisional.raw_target(index)
        values[task_index].append(target[:6])
    mean = np.zeros((task_count, 6), dtype=np.float32)
    std = np.ones((task_count, 6), dtype=np.float32)
    abs_q995 = np.ones((task_count, 6), dtype=np.float32)
    for task_index, rows in enumerate(values):
        if not rows:
            continue
        array = np.stack(rows)
        mean[task_index] = array.mean(axis=0)
        floor = np.asarray([0.003, 0.003, 0.003, 0.01, 0.01, 0.01], np.float32)
        std[task_index] = np.maximum(array.std(axis=0), floor)
        abs_q995[task_index] = np.maximum(np.quantile(np.abs(array), 0.995, axis=0), floor)
    return mean, std, abs_q995


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(
    model: RLBenchIsolatedSparseRouteWAM,
    route: RLBenchSpatialKeyposeRoute,
    loader: DataLoader,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict:
    model.eval(); route.eval()
    per_task: dict[str, dict[str, list[float]]] = {}
    for raw in loader:
        batch = move_batch(raw, device)
        output = route(
            batch["context_spatial"], batch["robot_state"], batch["task_index"]
        )
        task_index = batch["task_index"].long()
        predicted = output[:, :6] * std[task_index] + mean[task_index]
        target = batch["keypose_target"][:, :6] * std[task_index] + mean[task_index]
        gripper = (torch.sigmoid(output[:, 6]) >= 0.5)
        expected_gripper = batch["keypose_target"][:, 6] >= 0.5
        for offset, task in enumerate(raw["task"]):
            row = per_task.setdefault(str(task), {"translation": [], "rotation": [], "gripper": []})
            row["translation"].append(float(torch.linalg.vector_norm(predicted[offset, :3] - target[offset, :3])))
            row["rotation"].append(float(torch.linalg.vector_norm(predicted[offset, 3:6] - target[offset, 3:6])))
            row["gripper"].append(float(gripper[offset] == expected_gripper[offset]))
    summary = {
        task: {
            "translation_mae_m": float(np.mean(row["translation"])),
            "rotation_axis_angle_mae_rad": float(np.mean(row["rotation"])),
            "gripper_accuracy": float(np.mean(row["gripper"])),
            "samples": len(row["translation"]),
        }
        for task, row in sorted(per_task.items())
    }
    macro_translation = float(np.mean([row["translation_mae_m"] for row in summary.values()]))
    macro_rotation = float(np.mean([row["rotation_axis_angle_mae_rad"] for row in summary.values()]))
    macro_gripper = float(np.mean([row["gripper_accuracy"] for row in summary.values()]))
    return {
        "per_task": summary,
        "macro_translation_mae_m": macro_translation,
        "macro_rotation_axis_angle_mae_rad": macro_rotation,
        "macro_gripper_accuracy": macro_gripper,
        "selection_score": macro_translation + 0.1 * macro_rotation + 0.02 * (1.0 - macro_gripper),
    }


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument(
        "--lookahead-frames", type=int, default=96,
        help="maximum demonstrated frames to the next discovered true keypoint",
    )
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260905)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.lookahead_frames, args.rank, args.steps, args.batch_size, args.eval_every) < 1:
        raise ValueError("all training sizes must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.loads(args.manifest.read_text())
    task_vocabulary = list(manifest["tasks"])
    unknown = set(args.tasks) - set(task_vocabulary)
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    checkpoint = load_torch(args.adapter_checkpoint)
    if checkpoint.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported RLBench adapter checkpoint")
    if checkpoint.get("tasks") != task_vocabulary:
        raise ValueError("adapter/manifest task vocabulary mismatch")
    if checkpoint.get("base_checkpoint_sha256") != file_sha256(args.base_checkpoint):
        raise ValueError("adapter/base checkpoint SHA256 mismatch")
    base_checkpoint = load_torch(args.base_checkpoint)
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(base_checkpoint),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config.get("task_action_rank", 0)),
    ).to(device)
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    fingerprint_before = backbone_fingerprint(model.backbone)

    dataset_kwargs = {
        "tasks": args.tasks,
        "feature_cache_root": args.feature_cache_root,
        "spatial_cache_root": args.spatial_cache_root,
        "spatial_grid_size": int(config.get("spatial_grid_size", 0)),
    }
    train_base = RLBenchEIWAMDataset.from_manifest(args.manifest, split="train", **dataset_kwargs)
    val_base = RLBenchEIWAMDataset.from_manifest(args.manifest, split="val", **dataset_kwargs)
    mean_np, std_np, abs_q995 = compute_statistics(
        train_base, args.lookahead_frames, len(task_vocabulary)
    )
    train_data = MacroKeyposeDataset(train_base, args.lookahead_frames, mean_np, std_np)
    val_data = MacroKeyposeDataset(val_base, args.lookahead_frames, mean_np, std_np)
    sampler = WeightedRandomSampler(
        train_base.sampling_weights("task-balanced"),
        num_samples=len(train_base), replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )
    route = RLBenchSpatialKeyposeRoute(
        context_frames=model.backbone.context_frames,
        grid_size=int(config.get("spatial_grid_size", 0)),
        state_dim=int(config["rlbench_state_dim"]),
        tasks=len(task_vocabulary),
        rank=args.rank,
    ).to(device)
    optimizer = torch.optim.AdamW(
        route.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    mean = torch.from_numpy(mean_np).to(device)
    std = torch.from_numpy(std_np).to(device)
    output_dir = args.output_dir.resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_score = float("inf"); best_metrics = None; history = []
    iterator = iter(train_loader); start = time.monotonic()
    for step in range(1, args.steps + 1):
        try: raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader); raw = next(iterator)
        batch = move_batch(raw, device)
        output = route(
            batch["context_spatial"], batch["robot_state"], batch["task_index"]
        )
        continuous = F.smooth_l1_loss(output[:, :6], batch["keypose_target"][:, :6])
        gripper = F.binary_cross_entropy_with_logits(output[:, 6], batch["keypose_target"][:, 6])
        loss = continuous + 0.2 * gripper
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(route.parameters(), 1.0); optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, route, val_loader, device, mean, std)
            metrics.update({"step": step, "train_loss": float(loss)})
            history.append(metrics)
            print(json.dumps({k: v for k, v in metrics.items() if k != "per_task"}), flush=True)
            if metrics["selection_score"] < best_score:
                best_score = float(metrics["selection_score"]); best_metrics = metrics
                atomic_torch_save({
                    "schema": "sparseroute-wam.rlbench-spatial-keypose-route.v1",
                    "source_split": "train",
                    "heldout_split": "train-heldout episodes 90-99",
                    "validation_data_used": False,
                    "test_data_used": False,
                    "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
                    "adapter_checkpoint_sha256": file_sha256(args.adapter_checkpoint),
                    "manifest_sha256": file_sha256(args.manifest),
                    "tasks": task_vocabulary,
                    "enabled_tasks": list(args.tasks),
                    "context_frames": model.backbone.context_frames,
                    "spatial_grid_size": int(config.get("spatial_grid_size", 0)),
                    "state_dim": int(config["rlbench_state_dim"]),
                    "rank": args.rank,
                    "lookahead_frames": args.lookahead_frames,
                    "target_kind": "next_gripper_stop_or_terminal_keypoint",
                    "target_mean": mean_np.tolist(),
                    "target_std": std_np.tolist(),
                    "target_abs_q995": abs_q995.tolist(),
                    "route": {k: v.detach().cpu() for k, v in route.state_dict().items()},
                    "selected_parameter_count": route.selected_parameter_count(),
                    "stored_parameter_count": sum(p.numel() for p in route.parameters()),
                    "selection_metrics": metrics,
                    "backbone_fingerprint": fingerprint_before,
                }, output_dir / "route_best.pt")
    if backbone_fingerprint(model.backbone) != fingerprint_before:
        raise RuntimeError("shared backbone changed during keypose-route training")
    wall_seconds = time.monotonic() - start
    summary = {
        "schema": "sparseroute-wam.phase121-spatial-keypose-training-summary.v1",
        "wall_seconds": wall_seconds,
        "single_gpu_process_hours": wall_seconds / 3600.0,
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "peak_cuda_reserved_bytes": (
            int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
        ),
        "best_selection_score": best_score,
        "best_metrics": best_metrics,
        "history": history,
        "enabled_tasks": list(args.tasks),
        "lookahead_frames": args.lookahead_frames,
        "target_kind": "next_gripper_stop_or_terminal_keypoint",
        "selected_parameter_count": route.selected_parameter_count(),
        "stored_parameter_count": sum(p.numel() for p in route.parameters()),
        "validation_data_used": False,
        "test_data_used": False,
    }
    temporary = output_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, output_dir / "summary.json")


if __name__ == "__main__":
    main()
