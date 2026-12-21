"""Test whether frozen EI-WAM features identify train-only on-policy handoffs.

This is a diagnostic classifier, not an inference-time correction.  Positive
examples are the first few policy-visible observations after a failed train
rollout; negatives are clean training demonstrations.  Origins are disjoint
between classifier training and selection.  No benchmark validation/test
episodes or privileged simulator states enter the classifier.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import load_torch


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    if not len(positive) or not len(negative):
        return float("nan")
    return float(((positive[:, None] > negative[None, :]).mean()
                  + 0.5 * (positive[:, None] == negative[None, :]).mean()))


def choose_windows(dataset: RLBenchEIWAMDataset, handoff_steps: int,
                   negatives_per_episode: int) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {
        "train_positive": [], "train_negative": [], "train_recovered": [],
        "select_positive": [], "select_negative": [], "select_recovered": [],
    }
    originals: dict[int, list[int]] = {}
    recovered: dict[int, list[int]] = {}
    for index, window in enumerate(dataset.windows):
        episode = dataset.episodes[window.episode_index]
        if episode.episode_index >= 3000:
            origin = (episode.episode_index - 3000) // 16
            if 0 <= window.timestep - episode.min_training_timestep < handoff_steps:
                split = "select" if origin % 4 == 3 else "train"
                groups[f"{split}_positive"].append(index)
            elif window.timestep - episode.min_training_timestep >= 64:
                recovered.setdefault(window.episode_index, []).append(index)
        elif episode.episode_index < 1000:
            originals.setdefault(window.episode_index, []).append(index)
    for episode_position, indices in originals.items():
        origin = dataset.episodes[episode_position].episode_index
        split = "select" if origin % 4 == 3 else "train"
        positions = np.linspace(0, len(indices) - 1,
                                min(len(indices), negatives_per_episode), dtype=int)
        groups[f"{split}_negative"].extend(indices[int(i)] for i in positions)
    for episode_position, indices in recovered.items():
        episode = dataset.episodes[episode_position]
        origin = (episode.episode_index - 3000) // 16
        split = "select" if origin % 4 == 3 else "train"
        positions = np.linspace(0, len(indices) - 1, min(len(indices), 2), dtype=int)
        groups[f"{split}_recovered"].extend(indices[int(i)] for i in positions)
    if any(not values for values in groups.values()):
        raise ValueError(f"classifier split lacks positive or negative windows: "
                         f"{ {key: len(value) for key, value in groups.items()} }")
    return groups


def encode_windows(dataset: RLBenchEIWAMDataset, indices: list[int],
                   model, device: torch.device, batch_size: int) -> torch.Tensor:
    encoded = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            rows = [dataset[index] for index in indices[start:start + batch_size]]
            keys = ("robot_state", "task_index", "context_visual",
                    "context_spatial", "context_highres_spatial")
            batch = {key: torch.stack([row[key] for row in rows]).to(device)
                     for key in keys if key in rows[0]}
            encoded.append(model.encode_rlbench_context(batch).float().cpu())
    return torch.cat(encoded)


def scores(head: nn.Module, features: dict[str, torch.Tensor],
           device: torch.device) -> dict:
    head.eval()
    with torch.no_grad():
        pos = torch.sigmoid(head(features["select_positive"].to(device))).cpu().numpy().ravel()
        neg = torch.sigmoid(head(features["select_negative"].to(device))).cpu().numpy().ravel()
        recovered = torch.sigmoid(head(features["select_recovered"].to(device))).cpu().numpy().ravel()
    return {"auc": auc(pos, neg), "positive_mean": float(pos.mean()),
            "negative_mean": float(neg.mean()),
            "recovered_mean": float(recovered.mean()),
            "recovered_specificity_at_half": float((recovered < 0.5).mean()),
            "positive_recall_at_half": float((pos >= 0.5).mean()),
            "negative_specificity_at_half": float((neg < 0.5).mean()),
            "positive_count": len(pos), "negative_count": len(neg),
            "recovered_count": len(recovered)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--handoff-steps", type=int, default=8)
    parser.add_argument("--negatives-per-episode", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if min(args.handoff_steps, args.negatives_per_episode, args.steps,
           args.batch_size) < 1:
        raise ValueError("classifier sizes must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_torch(args.adapter)
    model = policy(args.base_checkpoint, checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dataset = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=args.tasks,
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    groups = choose_windows(dataset, args.handoff_steps, args.negatives_per_episode)
    features = {key: encode_windows(dataset, values, model, device, args.batch_size)
                for key, values in groups.items()}
    hidden = int(features["train_positive"].shape[1])
    head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64),
                         nn.SiLU(), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate,
                                  weight_decay=0.0001)
    train_pos = features["train_positive"].to(device)
    train_neg = features["train_negative"].to(device)
    history = []
    best = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        take = args.batch_size // 2
        pos = train_pos[torch.randint(len(train_pos), (take,), device=device)]
        neg = train_neg[torch.randint(len(train_neg), (args.batch_size - take,), device=device)]
        x = torch.cat((pos, neg))
        y = torch.cat((torch.ones(len(pos), 1, device=device),
                       torch.zeros(len(neg), 1, device=device)))
        head.train(); optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(x), y)
        loss.backward(); optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            report = {"step": step, "train_loss": float(loss.detach()),
                      **scores(head, features, device)}
            history.append(report)
            print(json.dumps(report), flush=True)
            if report["auc"] > best:
                best = report["auc"]
                torch.save({"schema": "sparseroute-wam.rlbench-onpolicy-gate-probe.v1",
                            "source_split": "train_only", "official_validation_used": False,
                            "sealed_test_used": False, "tasks": args.tasks,
                            "positive_definition": f"first {args.handoff_steps} handoff frames",
                            "origin_split": "source_index_mod4_3_heldout",
                            "selection": report,
                            "model": {key: value.detach().cpu()
                                      for key, value in head.state_dict().items()}},
                           args.output_dir / "gate_probe_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "sparseroute-wam.rlbench-onpolicy-gate-probe-summary.v1",
        "train_only": True, "official_validation_used": False,
        "sealed_test_used": False, "tasks": args.tasks,
        "group_counts": {key: len(value) for key, value in groups.items()},
        "best_select_auc": best, "history": history,
    }, indent=2))


if __name__ == "__main__":
    main()
