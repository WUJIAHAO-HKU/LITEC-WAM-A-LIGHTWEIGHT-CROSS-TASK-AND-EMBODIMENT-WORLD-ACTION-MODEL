#!/usr/bin/env python3
"""Test a frozen train-only recovery gate on newly held-out source origins."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import load_torch


def encode(data, indices, model):
    result = []
    with torch.no_grad():
        for start in range(0, len(indices), 16):
            rows = [data[index] for index in indices[start:start + 16]]
            batch = {
                key: torch.stack([row[key] for row in rows]).cuda()
                for key, value in rows[0].items()
                if isinstance(value, torch.Tensor)
            }
            result.append(model.encode_rlbench_context(batch).float())
    return torch.cat(result)


def auc(pos, neg):
    return float((pos[:, None] > neg[None]).mean()
                 + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--highres-spatial-cache-root", required=True)
    parser.add_argument("--origin-min-index", type=int, default=28)
    parser.add_argument("--origin-max-index", type=int, default=31)
    parser.add_argument("--handoff-steps", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = load_torch(args.adapter)
    gate_checkpoint = load_torch(args.gate)
    if gate_checkpoint.get("source_split") != "train_only":
        raise ValueError("gate must be trained on the train-only split")
    model = policy(args.base_checkpoint, checkpoint, torch.device("cuda"))
    state = gate_checkpoint["model"]
    hidden = int(state["1.weight"].shape[1])
    width = int(state["1.weight"].shape[0])
    gate = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width),
                         nn.SiLU(), nn.Linear(width, 1)).cuda().eval()
    gate.load_state_dict(state)
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["pick_and_lift"],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    positives, negatives, all_original = [], [], []
    for index, window in enumerate(data.windows):
        episode = data.episodes[window.episode_index]
        if episode.episode_index >= 3000:
            origin = (episode.episode_index - 3000) // 16
            if (args.origin_min_index <= origin <= args.origin_max_index
                    and 0 <= window.timestep - episode.min_training_timestep
                    < args.handoff_steps):
                positives.append(index)
        elif episode.episode_index < 64 and (
            episode.episode_index in range(args.origin_min_index,
                                           args.origin_max_index + 1)
        ) and 20 <= window.timestep < 20 + args.handoff_steps:
            negatives.append(index)
        elif episode.episode_index < 64 and 20 <= window.timestep < 20 + args.handoff_steps:
            all_original.append(index)
    if not positives or not negatives or not all_original:
        raise RuntimeError("transfer split has no positive or negative windows")
    with torch.no_grad():
        pos = torch.sigmoid(gate(encode(data, positives, model))).cpu().numpy().ravel()
        neg = torch.sigmoid(gate(encode(data, negatives, model))).cpu().numpy().ravel()
        all_neg = torch.sigmoid(gate(encode(data, all_original, model))).cpu().numpy().ravel()
    print(json.dumps({
        "positive_windows": len(pos), "matched_negative_windows": len(neg),
        "other_original_windows": len(all_neg),
        "matched_auc": auc(pos, neg), "other_original_auc": auc(pos, all_neg),
        "positive_mean": float(pos.mean()),
        "matched_negative_mean": float(neg.mean()),
        "other_original_mean": float(all_neg.mean()),
        "positive_recall_at_half": float((pos >= 0.5).mean()),
        "matched_negative_specificity_at_half": float((neg < 0.5).mean()),
        "positive_scores": [round(float(value), 4) for value in pos],
        "matched_negative_scores": [round(float(value), 4) for value in neg],
        "threshold_metrics": {
            str(threshold): {
                "positive_recall": float((pos >= threshold).mean()),
                "matched_negative_specificity": float((neg < threshold).mean()),
                "other_original_specificity": float((all_neg < threshold).mean()),
            }
            for threshold in (0.5, 0.7, 0.8, 0.9, 0.95)
        },
    }, indent=2))


if __name__ == "__main__":
    main()
