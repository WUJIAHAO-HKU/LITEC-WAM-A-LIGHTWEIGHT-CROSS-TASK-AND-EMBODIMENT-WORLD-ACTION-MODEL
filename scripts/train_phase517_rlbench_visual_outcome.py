#!/usr/bin/env python3
"""Fit a train-only visual task-outcome head for RLBench recovery gating."""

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sparseroute_wam.models.rlbench_keypose_route import RLBenchObservationProgress
from train_eiwam_arx5 import file_sha256, load_torch
from train_phase126_rlbench_point_route import PointRouteDataset


class VisualOutcomeDataset(Dataset):
    """Successful demonstrations split into unambiguous early/final states."""

    def __init__(
        self, root: Path, vocabulary: list[str], tasks: list[str],
        episode_start: int, episode_end: int, grid_size: int,
        point_cache_root: Path, negative_end: float = 0.75,
        positive_start: float = 0.90,
    ) -> None:
        mean = np.zeros((len(vocabulary), 6), np.float32)
        std = np.ones((len(vocabulary), 6), np.float32)
        self.base = PointRouteDataset(
            root, vocabulary, tasks, episode_start, episode_end, 1,
            mean, std, grid_size, point_cache_root, progress_condition=False,
        )
        self.samples: list[tuple[int, float]] = []
        for index, (file_index, timestep, _, _) in enumerate(self.base.samples):
            frames = len(self.base._episode(file_index)["states"])
            phase = float(timestep) / float(max(1, frames - 1))
            if phase <= negative_end:
                self.samples.append((index, 0.0))
            elif phase >= positive_start:
                self.samples.append((index, 1.0))
        if not self.samples:
            raise RuntimeError("visual-outcome dataset has no unambiguous samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        base_index, label = self.samples[index]
        row = self.base[base_index]
        return {
            "points": row["points"], "task_index": row["task_index"],
            "task": row["task"],
            "label": torch.tensor(label, dtype=torch.float32),
        }

    def sampling_weights(self) -> torch.Tensor:
        counts: dict[tuple[int, int], int] = {}
        keys = []
        for base_index, label in self.samples:
            task_index = int(self.base.samples[base_index][2])
            key = (task_index, int(label))
            counts[key] = counts.get(key, 0) + 1
            keys.append(key)
        return torch.tensor(
            [1.0 / counts[key] for key in keys], dtype=torch.double
        )


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    rows: dict[str, list[tuple[float, float]]] = {}
    for raw in loader:
        points = raw["points"].to(device)
        task_index = raw["task_index"].to(device).long()
        state = torch.zeros((len(points), 8), device=device)
        probability = torch.sigmoid(model(points, state, task_index))
        for task, observed, expected in zip(
            raw["task"], probability, raw["label"]
        ):
            rows.setdefault(str(task), []).append(
                (float(observed), float(expected))
            )
    detail = {}
    for task, values in sorted(rows.items()):
        probability = np.asarray([row[0] for row in values], np.float32)
        target = np.asarray([row[1] for row in values], np.float32)
        positive = target >= 0.5
        negative = ~positive
        prediction = probability >= 0.5
        tpr = float(np.mean(prediction[positive])) if np.any(positive) else 0.0
        tnr = float(np.mean(~prediction[negative])) if np.any(negative) else 0.0
        detail[task] = {
            "balanced_accuracy": 0.5 * (tpr + tnr),
            "true_positive_rate": tpr,
            "true_negative_rate": tnr,
            "brier": float(np.mean(np.square(probability - target))),
            "positive_probability": float(np.mean(probability[positive])),
            "negative_probability": float(np.mean(probability[negative])),
            "samples": int(len(values)),
        }
    macro_balanced_accuracy = float(np.mean([
        value["balanced_accuracy"] for value in detail.values()
    ]))
    macro_brier = float(np.mean([
        value["brier"] for value in detail.values()
    ]))
    return {
        "per_task": detail,
        "macro_balanced_accuracy": macro_balanced_accuracy,
        "macro_brier": macro_brier,
        "selection_score": (
            macro_brier + 0.25 * (1.0 - macro_balanced_accuracy)
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--point-cache-root", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--total-episodes", type=int, default=72)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--point-width", type=int, default=64)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--negative-end", type=float, default=0.75)
    parser.add_argument("--positive-start", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20260911)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.negative_end < args.positive_start < 1.0:
        raise ValueError(
            "outcome label boundaries must satisfy 0 < negative < positive < 1"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(args.manifest.read_text())
    vocabulary = [
        str(row["task"] if isinstance(row, dict) else row)
        for row in manifest["tasks"]
    ]
    if not set(args.tasks) <= set(vocabulary):
        raise ValueError(
            "visual-outcome tasks are absent from the fixed vocabulary"
        )
    adapter = load_torch(args.adapter_checkpoint)
    if adapter.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported RLBench adapter")
    train = VisualOutcomeDataset(
        args.data_root, vocabulary, args.tasks, 0, args.train_episodes,
        args.grid_size, args.point_cache_root, args.negative_end,
        args.positive_start,
    )
    heldout = VisualOutcomeDataset(
        args.data_root, vocabulary, args.tasks, args.train_episodes,
        args.total_episodes, args.grid_size, args.point_cache_root,
        args.negative_end, args.positive_start,
    )
    sampler = WeightedRandomSampler(
        train.sampling_weights(), len(train), replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    heldout_loader = DataLoader(
        heldout, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    model = RLBenchObservationProgress(
        state_dim=8, tasks=len(vocabulary), rank=args.rank,
        point_width=args.point_width, queries=args.queries,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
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
        task_index = raw["task_index"].to(device).long()
        label = raw["label"].to(device)
        state = torch.zeros((len(points), 8), device=device)
        logit = model(points, state, task_index)
        loss = F.binary_cross_entropy_with_logits(logit, label)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, heldout_loader, device)
            metrics.update({"step": step, "train_loss": float(loss)})
            history.append(metrics)
            print(json.dumps({
                key: value for key, value in metrics.items()
                if key != "per_task"
            }), flush=True)
            if metrics["selection_score"] < best:
                best = float(metrics["selection_score"])
                best_metrics = metrics
                checkpoint = {
                    "schema": "sparseroute-wam.rlbench-visual-outcome.v1",
                    "source_split": "train",
                    "validation_data_used": False,
                    "test_data_used": False,
                    "adapter_checkpoint_sha256": file_sha256(
                        args.adapter_checkpoint
                    ),
                    "tasks": vocabulary,
                    "enabled_tasks": list(args.tasks),
                    "train_episode_range": [0, args.train_episodes - 1],
                    "selection_episode_range": [
                        args.train_episodes, args.total_episodes - 1
                    ],
                    "negative_phase_end": args.negative_end,
                    "positive_phase_start": args.positive_start,
                    "visual_only": True,
                    "grid_size": args.grid_size,
                    "config": {
                        "state_dim": 8, "rank": args.rank,
                        "point_width": args.point_width,
                        "queries": args.queries,
                    },
                    "outcome_estimator": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "selection_metrics": metrics,
                    "parameter_count": sum(
                        parameter.numel() for parameter in model.parameters()
                    ),
                }
                temporary = output / "outcome_best.pt.tmp"
                torch.save(checkpoint, temporary)
                os.replace(temporary, output / "outcome_best.pt")
    summary = {
        "schema": "sparseroute-wam.phase517-visual-outcome-training.v1",
        "train_episode_range": [0, args.train_episodes - 1],
        "selection_episode_range": [
            args.train_episodes, args.total_episodes - 1
        ],
        "negative_phase_end": args.negative_end,
        "positive_phase_start": args.positive_start,
        "visual_only": True,
        "best_selection_score": best,
        "best_metrics": best_metrics,
        "history": history,
        "wall_seconds": time.monotonic() - started,
        "parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "validation_data_used": False,
        "test_data_used": False,
    }
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, output / "summary.json")


if __name__ == "__main__":
    main()

