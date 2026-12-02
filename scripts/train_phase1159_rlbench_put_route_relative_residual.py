#!/usr/bin/env python3
"""Train a train-only cross-episode route-relative PutUmbrella residual expert."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from sparseroute_wam.models.put_route_relative_residual_expert import (
    SCHEMA, TASK, SparseRouteRelativeResidual,
)


def transitions(actions: np.ndarray) -> tuple[int, int]:
    gripper = actions[:, 6]
    closed = np.flatnonzero(gripper < 0.5)
    close_at = int(closed[0]) if len(closed) else len(gripper) - 1
    opened = np.flatnonzero((np.arange(len(gripper)) > close_at) & (gripper >= 0.5))
    release_at = int(opened[0]) if len(opened) else len(gripper) - 1
    return close_at, release_at


def phase_coordinate(index: int, length: int, close_at: int, release_at: int):
    bounds = ((0, close_at), (close_at, release_at), (release_at, length - 1))
    for phase, (start, end) in enumerate(bounds):
        if index <= end or phase == 2:
            return phase, (index - start) / max(end - start, 1)
    return 2, 1.0


def phase_index(phase: int, fraction: float, length: int, close_at: int, release_at: int):
    bounds = ((0, close_at), (close_at, release_at), (release_at, length - 1))
    start, end = bounds[int(phase)]
    return int(np.clip(round(start + fraction * max(end - start, 1)), 0, length - 1))


def load_episodes(manifest: dict, split: str, feature_root: Path):
    root = Path(manifest["converted_root"])
    rows = [r for r in manifest["episodes"] if r["task"] == TASK and r["split"] == split]
    episodes = []
    for row in rows:
        episode = int(row["episode_index"])
        features = np.asarray(
            np.load(feature_root / TASK / "variation_0" / f"episode_{episode:03d}.npy"),
            np.float32,
        )
        actions = np.asarray(np.load(root / row["relative_path"] / "actions.npy"), np.float32)
        if len(features) != len(actions):
            raise ValueError(f"feature/action mismatch for episode {episode}")
        episodes.append((episode, features, actions, transitions(actions)))
    return episodes


def build_pairs(manifest: dict, split: str, feature_root: Path, stride: int):
    episodes = load_episodes(manifest, split, feature_root)
    mean = np.asarray(manifest["normalization"]["train"]["action_mean"], np.float32)
    std = np.asarray(manifest["normalization"]["train"]["action_std"], np.float32)
    visual, candidate, target = [], [], []
    offsets = (1, 7) if len(episodes) > 8 else (1, 3)
    for i, (_, current_features, current_actions, current_events) in enumerate(episodes):
        for offset in offsets:
            _, reference_features, reference_actions, reference_events = episodes[(i + offset) % len(episodes)]
            for t in range(0, len(current_actions) - 1, int(stride)):
                phase, fraction = phase_coordinate(t, len(current_actions), *current_events)
                j = phase_index(phase, fraction, len(reference_actions), *reference_events)
                current = current_features[t]
                reference = reference_features[j]
                visual.append(np.concatenate((
                    current.reshape(-1), reference.reshape(-1),
                    (current - reference).reshape(-1),
                )))
                candidate_action = (reference_actions[j] - mean) / std
                target_action = (current_actions[t] - mean) / std
                candidate.append(candidate_action)
                target.append(target_action)
    return tuple(np.asarray(x, np.float32) for x in (visual, candidate, target))


@torch.no_grad()
def evaluate(model, loader, residual_scale, device):
    model.eval()
    baseline, corrected, residual_error, route_counts = [], [], [], np.zeros(model.experts, np.int64)
    for visual, candidate, residual in loader:
        visual, candidate, residual = visual.to(device), candidate.to(device), residual.to(device)
        pred_z, routes, _ = model(visual, candidate)
        pred = pred_z * residual_scale
        expected = residual * residual_scale
        baseline.append(expected.abs().mean(dim=-1))
        corrected.append((pred - expected).abs().mean(dim=-1))
        residual_error.append((pred - expected).abs().mean(dim=-1))
        for route in routes.cpu().numpy().reshape(-1):
            route_counts[int(route)] += 1
    baseline_mae = float(torch.cat(baseline).mean())
    corrected_mae = float(torch.cat(corrected).mean())
    return {
        "baseline_action_mae": baseline_mae,
        "corrected_action_mae": corrected_mae,
        "relative_gain": (baseline_mae - corrected_mae) / max(baseline_mae, 1e-8),
        "route_counts": route_counts.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260975)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(args.manifest.read_text())
    contract = manifest["offline_split_contract"]
    if contract.get("official_validation_used") is not False or contract.get("sealed_test_used") is not False:
        raise RuntimeError("unsafe training manifest")
    train = build_pairs(manifest, "train", args.feature_cache_root, args.stride)
    val = build_pairs(manifest, "val", args.feature_cache_root, args.stride)
    visual_mean = train[0].mean(0); visual_scale = train[0].std(0).clip(1e-3)
    action_mean = train[1].mean(0); action_scale = train[1].std(0).clip(1e-3)
    train_residual = train[2] - train[1]; val_residual = val[2] - val[1]
    residual_scale_np = train_residual.std(0).clip(1e-3)

    def tensors(data, residual):
        return tuple(torch.from_numpy(x) for x in (
            (data[0] - visual_mean) / visual_scale,
            (data[1] - action_mean) / action_scale,
            residual / residual_scale_np,
        ))
    train_ds = TensorDataset(*tensors(train, train_residual))
    val_loader = DataLoader(TensorDataset(*tensors(val, val_residual)), batch_size=512)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = SparseRouteRelativeResidual(
        train[0].shape[1], args.width, args.experts, args.top_k
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    residual_scale = torch.from_numpy(residual_scale_np).to(device)
    iterator = iter(loader); best = float("inf"); history = []
    args.output_dir.mkdir(parents=True, exist_ok=True); started = time.monotonic()
    for step in range(1, args.steps + 1):
        try: visual, candidate, residual = next(iterator)
        except StopIteration: iterator = iter(loader); visual, candidate, residual = next(iterator)
        visual, candidate, residual = visual.to(device), candidate.to(device), residual.to(device)
        pred, _, balance = model(visual, candidate)
        loss = F.smooth_l1_loss(pred, residual) + 0.01 * balance
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, val_loader, residual_scale, device)
            row = {"step": step, "train_loss": float(loss), **metrics}; history.append(row)
            print(json.dumps(row), flush=True)
            score = metrics["corrected_action_mae"]
            payload = {
                "schema": SCHEMA, "task": TASK, "source_split": "train_0_63",
                "selection_split": "offline_selection_64_71",
                "official_validation_used": False, "sealed_test_used": False,
                "simulator_privileged_state_used": False,
                "feature_cache_root": str(args.feature_cache_root.resolve()),
                "config": {"visual_dim": train[0].shape[1], "width": args.width,
                           "experts": args.experts, "top_k": args.top_k},
                "normalization": {
                    "visual_mean": torch.from_numpy(visual_mean),
                    "visual_scale": torch.from_numpy(visual_scale),
                    "candidate_action_mean": torch.from_numpy(action_mean),
                    "candidate_action_scale": torch.from_numpy(action_scale),
                    "residual_scale": residual_scale.cpu(),
                },
                "state_dict": model.state_dict(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "history": history, "seed": args.seed,
            }
            tmp = args.output_dir / "expert_latest.pt.tmp"; torch.save(payload, tmp)
            os.replace(tmp, args.output_dir / "expert_latest.pt")
            if score < best:
                best = score; tmp = args.output_dir / "expert_best.pt.tmp"; torch.save(payload, tmp)
                os.replace(tmp, args.output_dir / "expert_best.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-phase1159-put-route-relative-training.v1",
        "task": TASK, "train_pairs": len(train[0]), "selection_pairs": len(val[0]),
        "best_corrected_action_mae": best,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "history": history, "wall_seconds": time.monotonic() - started,
        "official_validation_used": False, "sealed_test_used": False,
        "simulator_privileged_state_used": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
