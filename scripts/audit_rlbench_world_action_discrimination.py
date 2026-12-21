#!/usr/bin/env python3
"""Test whether frozen world dynamics distinguish expert from mismatched actions.

The audit uses only the manifest validation split, never simulator success labels.
Mismatched action chunks are permuted within the same task batch.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


def metric(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    l1 = F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=(1, 2))
    cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean(dim=1)
    return l1 + 0.5 * cosine


def audit_task(args: argparse.Namespace, model, task: str) -> dict:
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=[task],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=args.highres_query_grid_size,
    )
    count = min(args.max_windows, len(data))
    indices = np.linspace(0, len(data) - 1, count, dtype=int).tolist()
    rows = []
    generator = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for start in range(0, count, args.batch_size):
            selected = indices[start:start + args.batch_size]
            if len(selected) < 4:
                continue
            samples = [data[index] for index in selected]
            batch = {
                key: torch.stack([sample[key] for sample in samples]).cuda()
                for key, value in samples[0].items()
                if isinstance(value, torch.Tensor)
            }
            context = model.encode_rlbench_context(batch)
            correct_action = model.rlbench_action_codec.encode(batch["future_actions"])
            permutation = torch.randperm(len(selected), generator=generator).cuda()
            if bool(torch.any(permutation == torch.arange(len(selected), device="cuda"))):
                permutation = torch.arange(len(selected), device="cuda").roll(len(selected) // 2)
            wrong_action = correct_action[permutation]
            target = batch["future_visual"]
            correct_world = model.predict_rlbench_world(context, correct_action)
            wrong_world = model.predict_rlbench_world(context, wrong_action)
            correct_score = metric(correct_world["future_latent"], target)
            wrong_score = metric(wrong_world["future_latent"], target)
            phase_axis = torch.arange(model.phase_classes, device=context.device)
            correct_phase = (
                correct_world["phase_logits"].softmax(dim=-1) * phase_axis
            ).sum(dim=-1).mean(dim=1)
            wrong_phase = (
                wrong_world["phase_logits"].softmax(dim=-1) * phase_axis
            ).sum(dim=-1).mean(dim=1)
            true_phase = batch["phase_labels"].float().mean(dim=1)
            native_difference = (
                batch["future_actions"][:, 0, :6]
                - batch["future_actions"][permutation, 0, :6]
            ).norm(dim=-1)
            rows.extend(zip(
                correct_score.cpu().tolist(), wrong_score.cpu().tolist(),
                native_difference.cpu().tolist(),
                correct_phase.cpu().tolist(), wrong_phase.cpu().tolist(),
                true_phase.cpu().tolist(),
            ))
    values = np.asarray(rows, dtype=np.float64)
    if not len(values):
        raise RuntimeError(f"no complete world-action batches for {task}")
    margin = values[:, 1] - values[:, 0]
    phase_correct_error = np.abs(values[:, 3] - values[:, 5])
    phase_wrong_error = np.abs(values[:, 4] - values[:, 5])
    return {
        "task": task,
        "windows": len(values),
        "correct_future_error": float(values[:, 0].mean()),
        "mismatched_future_error": float(values[:, 1].mean()),
        "mean_wrong_minus_correct": float(margin.mean()),
        "paired_correct_preference": float((margin > 0).mean()),
        "mean_first_action_difference_normalized": float(values[:, 2].mean()),
        "phase_correct_absolute_error": float(phase_correct_error.mean()),
        "phase_wrong_absolute_error": float(phase_wrong_error.mean()),
        "phase_paired_correct_preference": float(
            (phase_correct_error < phase_wrong_error).mean()
        ),
        "phase_correct_minus_wrong_progress": float(
            (values[:, 3] - values[:, 4]).mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--highres-spatial-cache-root", required=True)
    parser.add_argument("--highres-query-grid-size", type=int, default=32)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if args.batch_size < 4 or args.max_windows < 4:
        raise ValueError("world-action audit needs at least four windows")
    torch.set_num_threads(4)
    checkpoint = load_torch(args.adapter)
    backbone = build_backbone(load_torch(args.base_checkpoint))
    model = make_model(checkpoint, backbone)
    print(json.dumps([audit_task(args, model, task) for task in args.task], indent=2))


if __name__ == "__main__":
    main()
