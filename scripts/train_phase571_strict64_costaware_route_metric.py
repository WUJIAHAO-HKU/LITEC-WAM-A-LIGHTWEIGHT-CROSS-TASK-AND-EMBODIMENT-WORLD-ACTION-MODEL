#!/usr/bin/env python3
"""Train a strict64 cost-aware, task-isolated low-rank route metric.

Unlike identity retrieval, this objective directly matches visual scene pairs
to demonstration action-trajectory similarity.  A small shared projection is
frozen across task calls while each task owns a rank-r residual adapter.
Only episodes 0--63 optimize weights; 64--71 select seed and per-task blend.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_phase568_strict64_route_metric import (
    OPTIMIZATION,
    SELECTION,
    TASKS,
    load_task,
    trajectory_cost,
)


BLEND_GRID = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


class CostAwareSparseRouteMetric(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, tasks: int, rank: int) -> None:
        super().__init__()
        self.shared = nn.Linear(input_dim, output_dim, bias=False)
        self.task_a = nn.Parameter(torch.empty(tasks, output_dim, rank))
        self.task_b = nn.Parameter(torch.zeros(tasks, rank, input_dim))
        nn.init.orthogonal_(self.shared.weight)
        nn.init.normal_(self.task_a, std=0.02)

    def projection(self, task_index: int) -> torch.Tensor:
        return self.shared.weight + self.task_a[task_index] @ self.task_b[task_index]

    def forward(self, values: torch.Tensor, task_index: int) -> torch.Tensor:
        return F.normalize(F.linear(values, self.projection(task_index)), dim=-1)


def train_model(
    datasets: list[dict], costs: list[np.ndarray], output_dim: int, rank: int,
    steps: int, batch_size: int, learning_rate: float, seed: int,
    cost_temperature: float, device: torch.device,
) -> CostAwareSparseRouteMetric:
    torch.manual_seed(seed)
    model = CostAwareSparseRouteMetric(
        datasets[0]["base"].shape[1], output_dim, len(datasets), rank
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_set = set(int(value) for value in OPTIMIZATION)
    eligible = [
        torch.tensor([
            index for index, label in enumerate(data["label"])
            if int(label) in train_set
        ])
        for data in datasets
    ]
    for step in range(steps):
        task_index = step % len(datasets)
        data = datasets[task_index]
        candidates = eligible[task_index]
        chosen = candidates[
            torch.randint(len(candidates), (batch_size,), generator=generator)
        ]
        query = torch.from_numpy(data["query"])[chosen].to(device)
        labels = torch.from_numpy(data["label"])[chosen].long().to(device)
        base = torch.from_numpy(data["base"])[OPTIMIZATION].to(device)
        query_embedding = model(query, task_index)
        base_embedding = model(base, task_index)
        logits = query_embedding @ base_embedding.T / 0.07
        cost = torch.from_numpy(costs[task_index]).to(device)[labels]
        targets = F.softmax(-cost / cost_temperature, dim=-1)
        loss = -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model


@torch.no_grad()
def selection_metrics(
    model: CostAwareSparseRouteMetric, datasets: list[dict],
    selection_costs: list[np.ndarray], device: torch.device,
) -> dict:
    per_task = {}
    selected_alphas = {}
    for task_index, (task, data, costs) in enumerate(zip(TASKS, datasets, selection_costs)):
        raw_base = torch.from_numpy(data["base"][OPTIMIZATION]).to(device)
        raw_query = torch.from_numpy(data["base"][SELECTION]).to(device)
        baseline = F.normalize(raw_query, dim=-1) @ F.normalize(raw_base, dim=-1).T
        learned = model(raw_query, task_index) @ model(raw_base, task_index).T
        oracle = costs.min(axis=1)
        by_alpha = {}
        for alpha in BLEND_GRID:
            score = (1.0 - alpha) * baseline + alpha * learned
            chosen = score.argmax(dim=1).cpu().numpy()
            selected = costs[np.arange(len(SELECTION)), chosen]
            regret = selected - oracle
            by_alpha[f"{alpha:.2f}"] = {
                "mean_trajectory_cost": float(selected.mean()),
                "mean_oracle_cost": float(oracle.mean()),
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
                "oracle_route_rate": float((chosen == costs.argmin(axis=1)).mean()),
            }
        selected_key = min(
            by_alpha,
            key=lambda key: (
                by_alpha[key]["mean_regret"],
                by_alpha[key]["median_regret"],
                float(key),
            ),
        )
        selected_alphas[task] = float(selected_key)
        per_task[task] = {
            "selected_blend_alpha": float(selected_key),
            "selected": by_alpha[selected_key],
            "baseline": by_alpha["0.00"],
            "by_alpha": by_alpha,
        }
    selected_regrets = [row["selected"]["mean_regret"] for row in per_task.values()]
    baseline_regrets = [row["baseline"]["mean_regret"] for row in per_task.values()]
    return {
        "macro_mean_regret": float(np.mean(selected_regrets)),
        "baseline_macro_mean_regret": float(np.mean(baseline_regrets)),
        "tasks_improved": sum(
            row["selected"]["mean_regret"] + 1e-8 < row["baseline"]["mean_regret"]
            for row in per_task.values()
        ),
        "selected_blend_alpha_by_task": selected_alphas,
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--output-dim", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--augmentations", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--cost-temperature", type=float, default=0.035)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260923, 20260924, 20260925])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    datasets = [
        load_task(args.trajectory_root, task, args.grid_size, args.augmentations, args.seeds[0])
        for task in TASKS
    ]
    train_costs = [
        trajectory_cost(
            [data["descriptor"][index] for index in OPTIMIZATION],
            [data["descriptor"][index] for index in OPTIMIZATION],
        )
        for data in datasets
    ]
    selection_costs = [
        trajectory_cost(
            [data["descriptor"][index] for index in SELECTION],
            [data["descriptor"][index] for index in OPTIMIZATION],
        )
        for data in datasets
    ]
    candidates = []
    states = {}
    for seed in args.seeds:
        model = train_model(
            datasets, train_costs, args.output_dim, args.rank, args.steps,
            args.batch_size, args.learning_rate, seed, args.cost_temperature, device,
        )
        metrics = selection_metrics(model, datasets, selection_costs, device)
        candidates.append({"seed": seed, **metrics})
        states[seed] = {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        }
        print(json.dumps({
            "seed": seed,
            "macro_mean_regret": metrics["macro_mean_regret"],
            "baseline_macro_mean_regret": metrics["baseline_macro_mean_regret"],
            "tasks_improved": metrics["tasks_improved"],
            "selected_blend_alpha_by_task": metrics["selected_blend_alpha_by_task"],
        }), flush=True)
    selected = min(
        candidates,
        key=lambda row: (
            row["macro_mean_regret"], -row["tasks_improved"], row["seed"]
        ),
    )
    per_task_choices = {}
    for task_index, task in enumerate(TASKS):
        candidate = min(
            candidates,
            key=lambda row: (
                row["per_task"][task]["selected"]["mean_regret"],
                row["per_task"][task]["selected"]["median_regret"],
                row["per_task"][task]["selected_blend_alpha"],
                row["seed"],
            ),
        )
        per_task_choices[task] = {
            "seed": candidate["seed"],
            "selected_blend_alpha": candidate["per_task"][task][
                "selected_blend_alpha"
            ],
            "selected": candidate["per_task"][task]["selected"],
            "baseline": candidate["per_task"][task]["baseline"],
            "task_index": task_index,
        }
    shared_seeds = sorted({row["seed"] for row in per_task_choices.values()})
    composed_state = {
        "shared_bank": torch.stack([
            states[seed]["shared.weight"] for seed in shared_seeds
        ]),
        "task_a": torch.stack([
            states[per_task_choices[task]["seed"]]["task_a"][task_index]
            for task_index, task in enumerate(TASKS)
        ]),
        "task_b": torch.stack([
            states[per_task_choices[task]["seed"]]["task_b"][task_index]
            for task_index, task in enumerate(TASKS)
        ]),
    }
    payload = {
        "schema": "sparseroute-wam.rlbench-strict64-costaware-sparse-route-metric.v4",
        "model": states[selected["seed"]],
        "config": {
            "input_dim": int(datasets[0]["base"].shape[1]),
            "output_dim": args.output_dim,
            "rank": args.rank,
            "tasks": list(TASKS),
            "grid_size": args.grid_size,
            "selected_seed": selected["seed"],
            "selected_blend_alpha_by_task": selected["selected_blend_alpha_by_task"],
        },
        "contract": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "development_used": False,
            "validation_used": False,
            "sealed_test_used": False,
            "selection_objective": "per-task minimum action-trajectory regret",
        },
        "selection": {"candidates": candidates, "selected": selected},
        "parameter_count": int(sum(value.numel() for value in states[selected["seed"]].values())),
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = dict(payload)
    summary.pop("model")
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    composed_payload = {
        "schema": "sparseroute-wam.rlbench-strict64-composed-costaware-route-metric.v5",
        "model": composed_state,
        "config": {
            "input_dim": int(datasets[0]["base"].shape[1]),
            "output_dim": args.output_dim,
            "rank": args.rank,
            "tasks": list(TASKS),
            "grid_size": args.grid_size,
            "shared_seeds": shared_seeds,
            "selected_shared_seed_by_task": {
                task: row["seed"] for task, row in per_task_choices.items()
            },
            "selected_blend_alpha_by_task": {
                task: row["selected_blend_alpha"]
                for task, row in per_task_choices.items()
            },
        },
        "contract": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "development_used": False,
            "validation_used": False,
            "sealed_test_used": False,
            "selection_objective": (
                "per-task minimum action-trajectory regret with sparse seed routing"
            ),
        },
        "selection": {
            "per_task": per_task_choices,
            "macro_mean_regret": float(np.mean([
                row["selected"]["mean_regret"]
                for row in per_task_choices.values()
            ])),
            "baseline_macro_mean_regret": float(np.mean([
                row["baseline"]["mean_regret"]
                for row in per_task_choices.values()
            ])),
            "tasks_improved": sum(
                row["selected"]["mean_regret"] + 1e-8
                < row["baseline"]["mean_regret"]
                for row in per_task_choices.values()
            ),
        },
        "parameter_count": int(sum(
            value.numel() for value in composed_state.values()
        )),
        "wall_seconds": time.perf_counter() - started,
    }
    composed_output = args.output.with_name(
        args.output.stem + "_composed" + args.output.suffix
    )
    torch.save(composed_payload, composed_output)
    composed_summary = dict(composed_payload)
    composed_summary.pop("model")
    composed_output.with_suffix(".summary.json").write_text(
        json.dumps(composed_summary, indent=2) + "\n"
    )
    print(json.dumps({
        "composed_checkpoint": str(composed_output),
        **composed_payload["selection"],
        "parameter_count": composed_payload["parameter_count"],
    }), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
