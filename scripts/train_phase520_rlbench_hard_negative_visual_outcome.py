#!/usr/bin/env python3
"""Calibrate a visual outcome head on policy-visible RLBench hard negatives."""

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


class TerminalOutcomeDataset(Dataset):
    """Successful demo terminals versus failed policy terminal observations."""

    def __init__(
        self,
        data_root: Path,
        capture_root: Path,
        result_root: Path,
        vocabulary: list[str],
        tasks: list[str],
        demo_start: int,
        demo_end: int,
        negative_seeds: list[int],
        grid_size: int,
        point_cache_root: Path,
        positive_start: float,
    ) -> None:
        mean = np.zeros((len(vocabulary), 6), np.float32)
        std = np.ones((len(vocabulary), 6), np.float32)
        self.base = PointRouteDataset(
            data_root, vocabulary, tasks, demo_start, demo_end, 1,
            mean, std, grid_size, point_cache_root, progress_condition=False,
        )
        self.positive_indices: list[int] = []
        for index, (file_index, timestep, _, _) in enumerate(self.base.samples):
            frames = len(self.base._episode(file_index)["states"])
            phase = float(timestep) / float(max(1, frames - 1))
            if phase >= positive_start:
                self.positive_indices.append(index)
        negative_seed_set = set(int(seed) for seed in negative_seeds)
        self.negative_files: list[tuple[Path, str, int]] = []
        for task in tasks:
            for seed in sorted(negative_seed_set):
                result = (
                    result_root / "closed_loop_gate" / f"{task}_seed{seed}"
                    / f"{task}.json"
                )
                if not result.is_file():
                    continue
                rows = json.loads(result.read_text()).get("rollouts", [])
                if len(rows) != 1 or bool(rows[0].get("success", False)):
                    continue
                for path in sorted((capture_root / task).glob(f"seed{seed}_*.npz")):
                    self.negative_files.append((path, task, vocabulary.index(task)))
        self.samples = (
            [("positive", index) for index in self.positive_indices]
            + [("negative", index) for index in range(len(self.negative_files))]
        )
        if not self.positive_indices or not self.negative_files:
            raise RuntimeError(
                "hard-negative outcome split requires demo positives and failed terminals"
            )
        covered = {task for _, task, _ in self.negative_files}
        missing = set(tasks) - covered
        if missing:
            raise RuntimeError(f"hard-negative split misses tasks: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        source, source_index = self.samples[index]
        if source == "positive":
            row = self.base[source_index]
            return {
                "points": row["points"],
                "task_index": row["task_index"],
                "task": row["task"],
                "label": torch.tensor(1.0, dtype=torch.float32),
                "source": "demo_positive",
            }
        path, task, task_index = self.negative_files[source_index]
        with np.load(path, allow_pickle=False) as payload:
            points = np.asarray(payload["point_features"], dtype=np.float32)
        return {
            "points": torch.from_numpy(points),
            "task_index": torch.tensor(task_index, dtype=torch.long),
            "task": task,
            "label": torch.tensor(0.0, dtype=torch.float32),
            "source": "policy_hard_negative",
        }

    def sampling_weights(self) -> torch.Tensor:
        keys: list[tuple[int, int]] = []
        for source, source_index in self.samples:
            if source == "positive":
                task_index = int(self.base.samples[source_index][2])
                keys.append((task_index, 1))
            else:
                keys.append((self.negative_files[source_index][2], 0))
        counts: dict[tuple[int, int], int] = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        return torch.tensor([1.0 / counts[key] for key in keys], dtype=torch.double)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    rows: dict[str, list[tuple[float, float, str]]] = {}
    for raw in loader:
        points = raw["points"].to(device)
        task_index = raw["task_index"].to(device).long()
        state = torch.zeros((len(points), 8), device=device)
        probability = torch.sigmoid(model(points, state, task_index))
        for task, observed, expected, source in zip(
            raw["task"], probability, raw["label"], raw["source"]
        ):
            rows.setdefault(str(task), []).append(
                (float(observed), float(expected), str(source))
            )
    detail = {}
    for task, values in sorted(rows.items()):
        probability = np.asarray([row[0] for row in values], np.float32)
        target = np.asarray([row[1] for row in values], np.float32)
        positive = target >= 0.5
        negative = ~positive
        if not np.any(positive) or not np.any(negative):
            raise RuntimeError(f"selection split lacks both classes for {task}")
        prediction = probability >= 0.5
        tpr = float(np.mean(prediction[positive]))
        tnr = float(np.mean(~prediction[negative]))
        ordered = np.unique(probability)
        thresholds = np.concatenate((
            np.asarray([0.0], np.float32),
            0.5 * (ordered[:-1] + ordered[1:]),
            np.asarray([1.000001], np.float32),
        ))
        calibrated = []
        for threshold in thresholds:
            threshold_prediction = probability >= float(threshold)
            threshold_tpr = float(np.mean(threshold_prediction[positive]))
            threshold_tnr = float(np.mean(~threshold_prediction[negative]))
            calibrated.append(
                (0.5 * (threshold_tpr + threshold_tnr), float(threshold))
            )
        calibrated_accuracy, calibrated_threshold = max(
            calibrated, key=lambda row: (row[0], -abs(row[1] - 0.5))
        )
        positive_brier = float(np.mean(np.square(probability[positive] - 1.0)))
        negative_brier = float(np.mean(np.square(probability[negative])))
        detail[task] = {
            "balanced_accuracy": 0.5 * (tpr + tnr),
            "true_positive_rate": tpr,
            "hard_negative_true_negative_rate": tnr,
            "calibrated_threshold": calibrated_threshold,
            "calibrated_balanced_accuracy": calibrated_accuracy,
            "balanced_brier": 0.5 * (positive_brier + negative_brier),
            "positive_probability": float(np.mean(probability[positive])),
            "hard_negative_probability": float(np.mean(probability[negative])),
            "positive_samples": int(np.sum(positive)),
            "hard_negative_samples": int(np.sum(negative)),
        }
    macro_balanced_accuracy = float(np.mean([
        value["balanced_accuracy"] for value in detail.values()
    ]))
    macro_calibrated_balanced_accuracy = float(np.mean([
        value["calibrated_balanced_accuracy"] for value in detail.values()
    ]))
    macro_balanced_brier = float(np.mean([
        value["balanced_brier"] for value in detail.values()
    ]))
    return {
        "per_task": detail,
        "macro_balanced_accuracy": macro_balanced_accuracy,
        "macro_calibrated_balanced_accuracy": macro_calibrated_balanced_accuracy,
        "macro_balanced_brier": macro_balanced_brier,
        "selection_score": (
            macro_balanced_brier
            + 0.25 * (1.0 - macro_calibrated_balanced_accuracy)
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--point-cache-root", type=Path, required=True)
    parser.add_argument("--hard-negative-root", type=Path, required=True)
    parser.add_argument("--hard-negative-result-root", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-outcome-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--train-negative-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--selection-negative-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--demo-train-episodes", type=int, default=64)
    parser.add_argument("--demo-total-episodes", type=int, default=72)
    parser.add_argument("--positive-start", type=float, default=0.90)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260914)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if set(args.train_negative_seeds) & set(args.selection_negative_seeds):
        raise ValueError("hard-negative train and selection seeds must be disjoint")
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
        raise ValueError("hard-negative tasks are absent from the fixed vocabulary")
    adapter = load_torch(args.adapter_checkpoint)
    if adapter.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported RLBench adapter")
    initial = load_torch(args.initial_outcome_checkpoint)
    if initial.get("schema") != "sparseroute-wam.rlbench-visual-outcome.v1":
        raise ValueError("hard-negative calibration requires Phase517 initialization")
    if initial.get("adapter_checkpoint_sha256") != file_sha256(args.adapter_checkpoint):
        raise ValueError("initial outcome/RLBench adapter SHA256 mismatch")
    config = initial["config"]
    train = TerminalOutcomeDataset(
        args.data_root, args.hard_negative_root, args.hard_negative_result_root,
        vocabulary, args.tasks, 0, args.demo_train_episodes,
        args.train_negative_seeds, args.grid_size, args.point_cache_root,
        args.positive_start,
    )
    heldout = TerminalOutcomeDataset(
        args.data_root, args.hard_negative_root, args.hard_negative_result_root,
        vocabulary, args.tasks, args.demo_train_episodes,
        args.demo_total_episodes, args.selection_negative_seeds,
        args.grid_size, args.point_cache_root, args.positive_start,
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
        state_dim=8, tasks=len(vocabulary), rank=int(config["rank"]),
        point_width=int(config["point_width"]), queries=int(config["queries"]),
    ).to(device)
    model.load_state_dict(initial["outcome_estimator"], strict=True)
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
                key: value for key, value in metrics.items() if key != "per_task"
            }), flush=True)
            if metrics["selection_score"] < best:
                best = float(metrics["selection_score"])
                best_metrics = metrics
                checkpoint = {
                    "schema": "sparseroute-wam.rlbench-visual-outcome.v2",
                    "source_split": "train_and_development_calibration",
                    "validation_data_used": False,
                    "test_data_used": False,
                    "adapter_checkpoint_sha256": file_sha256(args.adapter_checkpoint),
                    "initial_outcome_checkpoint_sha256": file_sha256(
                        args.initial_outcome_checkpoint
                    ),
                    "tasks": vocabulary,
                    "enabled_tasks": list(args.tasks),
                    "train_episode_range": [0, args.demo_train_episodes - 1],
                    "selection_episode_range": [
                        args.demo_train_episodes, args.demo_total_episodes - 1
                    ],
                    "hard_negative_train_seeds": list(args.train_negative_seeds),
                    "hard_negative_selection_seeds": list(
                        args.selection_negative_seeds
                    ),
                    "heldout_development_gate_seeds": list(range(730076, 730080)),
                    "positive_phase_start": args.positive_start,
                    "visual_only": True,
                    "grid_size": args.grid_size,
                    "config": dict(config),
                    "outcome_estimator": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "outcome_thresholds": {
                        task: float(row["calibrated_threshold"])
                        for task, row in metrics["per_task"].items()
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
        "schema": "sparseroute-wam.phase520-hard-negative-outcome-training.v1",
        "hard_negative_train_seeds": list(args.train_negative_seeds),
        "hard_negative_selection_seeds": list(args.selection_negative_seeds),
        "heldout_development_gate_seeds": list(range(730076, 730080)),
        "best_selection_score": best,
        "best_metrics": best_metrics,
        "history": history,
        "wall_seconds": time.monotonic() - started,
        "validation_data_used": False,
        "test_data_used": False,
    }
    temporary = output / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, output / "summary.json")


if __name__ == "__main__":
    main()
