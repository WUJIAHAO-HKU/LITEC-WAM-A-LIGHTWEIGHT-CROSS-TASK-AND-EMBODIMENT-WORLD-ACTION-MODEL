#!/usr/bin/env python3
"""Train a tiny train-only metric for robust RLBench trajectory routing.

The metric sees only demonstration episodes 0--79. Five-fold episode CV uses
early-frame and photometric perturbations to measure retrieval generalization;
validation, train-heldout rollout seeds, and sealed-test data are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_fridge",
)
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def initial_scene_feature(front_rgb: np.ndarray, wrist_rgb: np.ndarray, grid: int) -> np.ndarray:
    from PIL import Image

    resampling = getattr(Image, "Resampling", Image).BILINEAR
    views = []
    for value in (front_rgb, wrist_rgb):
        rgb = np.asarray(value, dtype=np.uint8)
        small = np.asarray(
            Image.fromarray(rgb).resize((grid, grid), resampling), dtype=np.float32
        ) / 255.0
        mean = small.mean(axis=(0, 1), keepdims=True)
        scale = np.maximum(small.std(axis=(0, 1), keepdims=True), 0.05)
        views.append(((small - mean) / scale).reshape(-1))
    feature = np.concatenate(views).astype(np.float32)
    feature /= max(float(np.linalg.norm(feature)), 1e-8)
    return feature


def translate_edge(rgb: np.ndarray, dx: int, dy: int) -> np.ndarray:
    value = np.asarray(rgb)
    height, width = value.shape[:2]
    padded = np.pad(value, ((2, 2), (2, 2), (0, 0)), mode="edge")
    y0 = 2 - int(dy)
    x0 = 2 - int(dx)
    return padded[y0 : y0 + height, x0 : x0 + width]


def augment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    value = translate_edge(rgb, int(rng.integers(-2, 3)), int(rng.integers(-2, 3)))
    value = value.astype(np.float32)
    channel = rng.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
    gain = float(rng.uniform(0.78, 1.22))
    bias = float(rng.uniform(-12.0, 12.0))
    noise = rng.normal(0.0, rng.uniform(0.0, 4.0), size=value.shape)
    return np.clip(value * channel * gain + bias + noise, 0.0, 255.0).astype(np.uint8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SparseRouteMetric(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, tasks: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, output_dim, bias=False)
        self.task_log_scale = nn.Embedding(tasks, output_dim)
        nn.init.orthogonal_(self.projection.weight)
        nn.init.zeros_(self.task_log_scale.weight)

    def forward(self, features: torch.Tensor, task_index: int) -> torch.Tensor:
        projected = self.projection(features)
        scale = torch.exp(self.task_log_scale.weight[int(task_index)]).clamp(0.25, 4.0)
        return F.normalize(projected * scale, dim=-1)


def load_task(root: Path, task: str, grid: int, variants: int, seed: int) -> dict:
    paths = sorted(
        (root / task).glob("variation*/episode*.npz"),
        key=lambda p: int(p.stem[len("episode") :]),
    )
    paths = [p for p in paths if int(p.stem[len("episode") :]) <= 79]
    if len(paths) != 80:
        raise RuntimeError(f"expected 80 train episodes for {task}, found {len(paths)}")
    bases, queries, labels = [], [], []
    for episode_index, path in enumerate(paths):
        with np.load(path) as episode:
            front = np.asarray(episode["front_rgb"])
            wrist = np.asarray(episode["wrist_rgb"])
            bases.append(initial_scene_feature(front[0], wrist[0], grid))
            frame_ids = sorted(set([0, min(1, len(front) - 1), min(2, len(front) - 1)]))
            for frame_id in frame_ids:
                queries.append(initial_scene_feature(front[frame_id], wrist[frame_id], grid))
                labels.append(episode_index)
                for variant in range(variants):
                    rng = np.random.default_rng(seed + episode_index * 1009 + frame_id * 37 + variant)
                    queries.append(initial_scene_feature(
                        augment(front[frame_id], rng), augment(wrist[frame_id], rng), grid
                    ))
                    labels.append(episode_index)
    return {
        "paths": [str(path) for path in paths],
        "base": np.stack(bases).astype(np.float32),
        "query": np.stack(queries).astype(np.float32),
        "label": np.asarray(labels, dtype=np.int64),
    }


def retrieval_metrics_from_scores(scores: torch.Tensor, labels: torch.Tensor) -> dict:
    ranking = torch.argsort(scores, dim=1, descending=True)
    return {
        "top1": float((ranking[:, 0] == labels).float().mean()),
        "top5": float((ranking[:, :5] == labels[:, None]).any(dim=1).float().mean()),
        "mean_reciprocal_rank": float(
            (1.0 / ((ranking == labels[:, None]).float().argmax(dim=1).float() + 1.0)).mean()
        ),
        "queries": int(len(scores)),
    }


def retrieval_metrics(query: torch.Tensor, base: torch.Tensor, labels: torch.Tensor) -> dict:
    return retrieval_metrics_from_scores(query @ base.T, labels)


def train_model(
    datasets: list[dict], train_episodes: np.ndarray, output_dim: int,
    steps: int, batch_size: int, learning_rate: float, seed: int, device: torch.device,
) -> SparseRouteMetric:
    torch.manual_seed(seed)
    model = SparseRouteMetric(datasets[0]["base"].shape[1], output_dim, len(datasets)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_set = set(int(x) for x in train_episodes)
    eligible = [
        torch.tensor([i for i, label in enumerate(data["label"]) if int(label) in train_set])
        for data in datasets
    ]
    base_indices = torch.as_tensor(train_episodes, dtype=torch.long, device=device)
    for step in range(steps):
        task_index = step % len(datasets)
        data = datasets[task_index]
        candidates = eligible[task_index]
        chosen = candidates[torch.randint(len(candidates), (batch_size,), generator=generator)]
        query = torch.from_numpy(data["query"])[chosen].to(device)
        global_label = torch.from_numpy(data["label"])[chosen].to(device)
        label_map = torch.full((80,), -1, dtype=torch.long, device=device)
        label_map[base_indices] = torch.arange(len(base_indices), device=device)
        labels = label_map[global_label]
        base = torch.from_numpy(data["base"])[train_episodes].to(device)
        query_embedding = model(query, task_index)
        base_embedding = model(base, task_index)
        logits = query_embedding @ base_embedding.T / 0.07
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model


@torch.no_grad()
def evaluate_fold(
    model: SparseRouteMetric, datasets: list[dict], heldout: np.ndarray,
    device: torch.device,
) -> tuple[dict, dict, dict[str, dict]]:
    learned, baseline = {}, {}
    blended = {f"{alpha:.2f}": {} for alpha in BLEND_GRID}
    heldout_set = set(int(x) for x in heldout)
    for task_index, data in enumerate(datasets):
        query_indices = np.asarray(
            [i for i, label in enumerate(data["label"]) if int(label) in heldout_set]
        )
        query = torch.from_numpy(data["query"])[query_indices].to(device)
        base = torch.from_numpy(data["base"])[heldout].to(device)
        global_labels = data["label"][query_indices]
        label_map = {int(value): index for index, value in enumerate(heldout)}
        labels = torch.tensor([label_map[int(x)] for x in global_labels], device=device)
        baseline_scores = F.normalize(query, dim=-1) @ F.normalize(base, dim=-1).T
        learned_scores = model(query, task_index) @ model(base, task_index).T
        baseline[TASKS[task_index]] = retrieval_metrics_from_scores(baseline_scores, labels)
        learned[TASKS[task_index]] = retrieval_metrics_from_scores(learned_scores, labels)
        for alpha in BLEND_GRID:
            scores = (1.0 - alpha) * baseline_scores + alpha * learned_scores
            blended[f"{alpha:.2f}"][TASKS[task_index]] = retrieval_metrics_from_scores(
                scores, labels
            )
    return learned, baseline, blended


def macro(rows: list[dict], field: str) -> float:
    return float(np.mean([task[field] for fold in rows for task in fold.values()]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--augmentations", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-steps", type=int, default=600)
    parser.add_argument("--final-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260905)
    args = parser.parse_args()
    if 80 % args.folds:
        raise ValueError("fold count must divide 80 train episodes")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    datasets = [
        load_task(args.trajectory_root, task, args.grid_size, args.augmentations, args.seed)
        for task in TASKS
    ]
    cv_learned, cv_baseline = [], []
    cv_blended = {f"{alpha:.2f}": [] for alpha in BLEND_GRID}
    all_indices = np.arange(80)
    for fold in range(args.folds):
        heldout = all_indices[all_indices % args.folds == fold]
        train = all_indices[all_indices % args.folds != fold]
        model = train_model(
            datasets, train, args.output_dim, args.cv_steps, args.batch_size,
            args.learning_rate, args.seed + fold, device,
        )
        learned, baseline, blended = evaluate_fold(model, datasets, heldout, device)
        cv_learned.append(learned)
        cv_baseline.append(baseline)
        for key, task_metrics in blended.items():
            cv_blended[key].append(task_metrics)
        print(json.dumps({
            "fold": fold,
            "learned": learned,
            "baseline": baseline,
            "blended": blended,
        }), flush=True)
    blend_summary = {
        key: {
            "macro_top1": macro(rows, "top1"),
            "macro_top5": macro(rows, "top5"),
            "macro_mean_reciprocal_rank": macro(rows, "mean_reciprocal_rank"),
        }
        for key, rows in cv_blended.items()
    }
    # Conservative deterministic tie break: prefer less learned-metric influence.
    selected_blend_key = max(
        blend_summary,
        key=lambda key: (
            blend_summary[key]["macro_top1"],
            blend_summary[key]["macro_mean_reciprocal_rank"],
            -float(key),
        ),
    )
    final = train_model(
        datasets, all_indices, args.output_dim, args.final_steps, args.batch_size,
        args.learning_rate, args.seed + 100, device,
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-train-only-sparse-route-metric.v2",
        "model": final.state_dict(),
        "config": {
            "input_dim": int(datasets[0]["base"].shape[1]),
            "output_dim": args.output_dim,
            "tasks": list(TASKS),
            "grid_size": args.grid_size,
            "blend_grid": list(BLEND_GRID),
            "selected_blend_alpha": float(selected_blend_key),
        },
        "contract": {
            "demonstration_episode_indices": [0, 79],
            "validation_used": False,
            "trainheldout_used": False,
            "sealed_test_used": False,
            "augmentation": "early frames plus deterministic train-only photometric/translation perturbations",
            "blend_selection": "five-fold episode CV on demonstrations 0-79 only; maximize macro top-1 then MRR; conservative lower-alpha tie break",
        },
        "cross_validation": {
            "folds": args.folds,
            "learned": cv_learned,
            "baseline": cv_baseline,
            "macro_top1_learned": macro(cv_learned, "top1"),
            "macro_top1_baseline": macro(cv_baseline, "top1"),
            "macro_top5_learned": macro(cv_learned, "top5"),
            "macro_top5_baseline": macro(cv_baseline, "top5"),
            "blended_by_alpha": blend_summary,
            "selected_blend_alpha": float(selected_blend_key),
            "selected_blend_metrics": blend_summary[selected_blend_key],
        },
        "parameter_count": sum(p.numel() for p in final.parameters()),
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = dict(payload)
    summary.pop("model")
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(args.output), "summary": str(summary_path), "sha256": sha256(summary_path), **summary["cross_validation"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
