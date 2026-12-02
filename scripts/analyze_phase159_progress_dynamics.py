#!/usr/bin/env python3
"""Measure observation-progress temporal stability on train-heldout demos only."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparseroute_wam.models.rlbench_keypose_route import RLBenchObservationProgress
from train_eiwam_arx5 import load_torch
from train_phase126_rlbench_point_route import PointRouteDataset


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--point-cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode-start", type=int, default=80)
    parser.add_argument("--episode-end", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def latch(values: np.ndarray, cap: float) -> np.ndarray:
    output = np.empty_like(values)
    previous = None
    for index, observed in enumerate(values):
        current = float(np.clip(observed, 0.0, 1.0))
        if previous is not None:
            current = max(previous, min(current, previous + cap))
        output[index] = current
        previous = current
    return output


@torch.no_grad()
def main() -> None:
    args = arguments()
    checkpoint = load_torch(args.checkpoint)
    if checkpoint.get("schema") != "sparseroute-wam.rlbench-point-route.v4":
        raise ValueError("expected PointRoute-v4 checkpoint")
    manifest = json.loads(args.manifest.read_text())
    vocabulary = [str(row["task"]) for row in manifest["tasks"]]
    tasks = [str(task) for task in checkpoint["enabled_tasks"]]
    dataset = PointRouteDataset(
        args.data_root, vocabulary, tasks, args.episode_start, args.episode_end,
        int(checkpoint["horizon"]), np.asarray(checkpoint["target_mean"], np.float32),
        np.asarray(checkpoint["target_std"], np.float32),
        int(checkpoint["point_grid_size"]), args.point_cache_root,
        progress_condition=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=6)
    config = checkpoint["progress_estimator_config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RLBenchObservationProgress(
        state_dim=int(config["state_dim"]), tasks=len(vocabulary),
        rank=int(config["rank"]), point_width=int(config["point_width"]),
        queries=int(config["queries"]),
    ).to(device)
    model.load_state_dict(checkpoint["progress_estimator"], strict=True)
    model.eval()
    predictions = []
    targets = []
    for raw in loader:
        prediction = torch.sigmoid(model(
            raw["points"].to(device), raw["state"][:, :8].to(device),
            raw["task_index"].long().to(device),
        ))
        predictions.extend(prediction.cpu().numpy().tolist())
        targets.extend(raw["state"][:, 8].numpy().tolist())
    predictions = np.asarray(predictions, np.float32)
    targets = np.asarray(targets, np.float32)
    by_file: dict[int, list[int]] = defaultdict(list)
    for index, (file_index, _, _, _) in enumerate(dataset.samples):
        by_file[file_index].append(index)
    jumps = []
    regressions = 0
    pairs = 0
    metrics = {}
    for cap in (0.02, 0.05, 0.10, 0.15):
        errors = []
        for indices in by_file.values():
            raw = predictions[indices]
            expected = targets[indices]
            filtered = latch(raw, cap)
            errors.extend(np.abs(filtered - expected).tolist())
            if cap == 0.15 and len(raw) > 1:
                delta = np.diff(raw)
                jumps.extend(delta[delta > 0].tolist())
                regressions += int(np.sum(delta < 0))
                pairs += len(delta)
        metrics[str(cap)] = {
            "latched_mae": float(np.mean(errors)),
            "latched_within_0_10": float(np.mean(np.asarray(errors) <= 0.10)),
        }
    positive = np.asarray(jumps, np.float32)
    payload = {
        "split": "trainheldout", "episode_range": [args.episode_start, args.episode_end - 1],
        "raw_mae": float(np.mean(np.abs(predictions - targets))),
        "raw_regression_rate": float(regressions / max(1, pairs)),
        "positive_jump_quantiles": {
            key: float(np.quantile(positive, quantile))
            for key, quantile in (("p50", .50), ("p90", .90), ("p95", .95), ("p99", .99))
        },
        "caps": metrics, "validation_used": False, "test_data_used": False,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
