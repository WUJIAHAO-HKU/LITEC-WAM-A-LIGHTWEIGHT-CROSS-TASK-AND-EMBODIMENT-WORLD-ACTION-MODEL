#!/usr/bin/env python3
"""Fit a train-only observation-grounded phase head onto a frozen PointRoute-v3."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from sparseroute_wam.models.rlbench_keypose_route import RLBenchObservationProgress
from train_eiwam_arx5 import load_torch
from train_phase126_rlbench_point_route import PointRouteDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--point-cache-root", type=Path, required=True)
    parser.add_argument("--base-route-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=80)
    parser.add_argument("--total-episodes", type=int, default=90)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--point-width", type=int, default=64)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20265900)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    per_task: dict[str, list[tuple[float, float]]] = {}
    for raw in loader:
        points = raw["points"].to(device)
        state = raw["state"].to(device)
        task_index = raw["task_index"].to(device).long()
        prediction = torch.sigmoid(model(points, state[:, :8], task_index))
        target = state[:, 8]
        for task, observed, expected in zip(raw["task"], prediction, target):
            per_task.setdefault(str(task), []).append((float(observed), float(expected)))
    detail = {}
    for task, rows in sorted(per_task.items()):
        prediction = np.asarray([row[0] for row in rows], np.float32)
        target = np.asarray([row[1] for row in rows], np.float32)
        error = prediction - target
        detail[task] = {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "within_0_10": float(np.mean(np.abs(error) <= 0.10)),
            "samples": int(len(rows)),
        }
    return {
        "per_task": detail,
        "macro_mae": float(np.mean([value["mae"] for value in detail.values()])),
        "macro_rmse": float(np.mean([value["rmse"] for value in detail.values()])),
        "macro_within_0_10": float(
            np.mean([value["within_0_10"] for value in detail.values()])
        ),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base = load_torch(args.base_route_checkpoint)
    if base.get("schema") != "sparseroute-wam.rlbench-point-route.v3":
        raise ValueError("observation progress requires a PointRoute-v3 base checkpoint")
    if int(base.get("state_dim", -1)) != 9 or not base.get("progress_condition"):
        raise ValueError("base route must have normalized demonstration progress conditioning")
    manifest = json.loads(args.manifest.read_text())
    vocabulary = [
        str(row["task"] if isinstance(row, dict) else row)
        for row in manifest["tasks"]
    ]
    if tuple(base.get("tasks", ())) != tuple(vocabulary):
        raise ValueError("base route/manifest vocabulary mismatch")
    tasks = [str(task) for task in base.get("enabled_tasks", ())]
    if not tasks:
        raise ValueError("base route has no enabled tasks")

    mean = np.asarray(base["target_mean"], np.float32)
    std = np.asarray(base["target_std"], np.float32)
    horizon = int(base["horizon"])
    grid_size = int(base["point_grid_size"])
    train = PointRouteDataset(
        args.data_root, vocabulary, tasks, 0, args.train_episodes, horizon,
        mean, std, grid_size, args.point_cache_root, progress_condition=True,
    )
    heldout = PointRouteDataset(
        args.data_root, vocabulary, tasks, args.train_episodes, args.total_episodes,
        horizon, mean, std, grid_size, args.point_cache_root,
        progress_condition=True,
    )
    sampler = WeightedRandomSampler(
        train.sampling_weights(), len(train), replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )
    heldout_loader = DataLoader(
        heldout, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, persistent_workers=args.workers > 0,
    )
    model = RLBenchObservationProgress(
        state_dim=8, tasks=len(vocabulary), rank=args.rank,
        point_width=args.point_width, queries=args.queries,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    iterator = iter(train_loader)
    best = float("inf")
    best_metrics = None
    history = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        points = raw["points"].to(device)
        state = raw["state"].to(device)
        task_index = raw["task_index"].to(device).long()
        logit = model(points, state[:, :8], task_index)
        # BCE with continuous targets is a calibrated ordinal phase regression
        # objective and gives stronger boundary gradients than plain MSE.
        loss = F.binary_cross_entropy_with_logits(logit, state[:, 8])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, heldout_loader, device)
            metrics.update({"step": step, "train_loss": float(loss)})
            history.append(metrics)
            print(json.dumps({k: v for k, v in metrics.items() if k != "per_task"}), flush=True)
            if metrics["macro_mae"] < best:
                best = float(metrics["macro_mae"])
                best_metrics = metrics
                combined = dict(base)
                combined.update({
                    "schema": "sparseroute-wam.rlbench-point-route.v4",
                    "observation_grounded_progress": True,
                    "progress_estimator_config": {
                        "state_dim": 8,
                        "rank": args.rank,
                        "point_width": args.point_width,
                        "queries": args.queries,
                    },
                    "progress_estimator": {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                    "progress_selection_metrics": metrics,
                    "progress_source_split": "train",
                    "progress_train_episode_range": [0, args.train_episodes - 1],
                    "progress_selection_episode_range": [
                        args.train_episodes, args.total_episodes - 1,
                    ],
                    "validation_data_used": False,
                    "test_data_used": False,
                    "selected_parameter_count": int(base["selected_parameter_count"])
                    + model.selected_parameter_count(),
                    "stored_parameter_count": int(base["stored_parameter_count"])
                    + sum(parameter.numel() for parameter in model.parameters()),
                })
                temporary = output_dir / "route_best.pt.tmp"
                torch.save(combined, temporary)
                os.replace(temporary, output_dir / "route_best.pt")
    summary = {
        "schema": "sparseroute-wam.phase159-observation-progress-training.v1",
        "base_route_checkpoint": str(args.base_route_checkpoint.resolve()),
        "enabled_tasks": tasks,
        "train_episode_range": [0, args.train_episodes - 1],
        "selection_episode_range": [args.train_episodes, args.total_episodes - 1],
        "best_macro_mae": best,
        "best_metrics": best_metrics,
        "history": history,
        "wall_seconds": time.monotonic() - started,
        "progress_estimator_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "validation_data_used": False,
        "test_data_used": False,
    }
    temporary = output_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, output_dir / "summary.json")


if __name__ == "__main__":
    main()
