#!/usr/bin/env python3
"""Calibrate conservative world-goal candidate reranking without success labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_libero_world_action_discrimination import (
    build_model,
    goal_distance,
    load_train_goals,
)
from sparseroute_wam.data import LiberoHDF5Dataset


def normalize_instruction(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--goal-bank-output", type=Path, required=True)
    parser.add_argument("--windows-per-task", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = build_model(args.checkpoint, device)
    dataset = LiberoHDF5Dataset.from_manifest(
        args.manifest, split="val", context_frames=model.context_frames,
        horizon=model.action_flow.horizon, image_size=64, include_wrist=model.use_wrist,
    )
    goals = load_train_goals(args.manifest, device, 20)
    args.goal_bank_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {normalize_instruction(task): images.float().cpu() for task, images in goals.items()},
        args.goal_bank_output,
    )
    task_indices: dict[str, list[int]] = {}
    for index, window in enumerate(dataset.windows):
        task_indices.setdefault(dataset.tasks[window.file_index], []).append(index)

    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    totals = {alpha: {"continuous_l1": 0.0, "first_continuous_l1": 0.0, "gripper_accuracy": 0.0, "count": 0} for alpha in alphas}
    selection = {"mean_selected": 0, "raw_selected": 0, "count": 0}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for task, indices in sorted(task_indices.items()):
            count = min(args.windows_per_task, len(indices))
            chosen = [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=int)]
            for start in range(0, len(chosen), args.batch_size):
                subset = chosen[start : start + args.batch_size]
                samples = [dataset[index] for index in subset]
                batch = {
                    key: torch.stack([sample[key] for sample in samples]).to(device)
                    for key in (
                        "context_rgb", "context_wrist", "robot_state", "future_actions",
                        "language_features", "language_tokens", "language_mask", "action_history",
                    ) if key in samples[0]
                }
                context = model.encode_context(
                    batch["context_rgb"], batch["robot_state"], batch.get("language_features"),
                    batch.get("language_tokens"), batch.get("language_mask"),
                    batch.get("context_wrist"), batch.get("action_history"),
                )
                routed = model.action_context(context)
                raw = torch.stack(
                    [model.action_flow.sample(routed, steps=args.flow_steps) for _ in range(args.samples)]
                )
                mean = raw.mean(dim=0)
                candidates = torch.cat((mean[None], raw), dim=0)
                candidate_scores = []
                for candidate in candidates:
                    predicted = model.predict_world(context, candidate)["future_rgb"]
                    candidate_scores.append(goal_distance(predicted, goals[task]))
                scores = torch.stack(candidate_scores)
                best_index = scores.argmin(dim=0)
                batch_index = torch.arange(mean.shape[0], device=device)
                best = candidates.permute(1, 0, 2, 3)[batch_index, best_index]
                selection["mean_selected"] += int((best_index == 0).sum())
                selection["raw_selected"] += int((best_index != 0).sum())
                selection["count"] += int(mean.shape[0])
                target = batch["future_actions"]
                for alpha in alphas:
                    action = mean + alpha * (best - mean)
                    row = totals[alpha]
                    row["continuous_l1"] += float((action[..., :6] - target[..., :6]).abs().mean(dim=(1, 2)).sum())
                    row["first_continuous_l1"] += float((action[:, 0, :6] - target[:, 0, :6]).abs().mean(dim=1).sum())
                    row["gripper_accuracy"] += float(((action[..., 6] > 0) == (target[..., 6] > 0)).float().mean(dim=1).sum())
                    row["count"] += int(action.shape[0])
    metrics = {
        str(alpha): {
            key: value / row["count"] for key, value in row.items() if key != "count"
        } | {"windows": row["count"]}
        for alpha, row in totals.items()
    }
    best_alpha = min(alphas, key=lambda alpha: metrics[str(alpha)]["first_continuous_l1"])
    output = {
        "schema": "sparseroute-wam.libero-world-goal-calibration.v1",
        "protocol": {
            "split": "val", "success_labels_used": False,
            "goal_source": "terminal train-demo frames", "samples": args.samples,
            "selection": "minimum predicted terminal-goal distance, including sample mean",
            "selection_metric": "first-step continuous action L1 to held-out demonstration",
        },
        "selection": selection,
        "alphas": metrics,
        "selected_alpha": best_alpha,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
