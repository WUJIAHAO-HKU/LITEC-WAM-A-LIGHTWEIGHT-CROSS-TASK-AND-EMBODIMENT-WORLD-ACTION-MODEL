#!/usr/bin/env python3
"""Train a tiny route-domain, tail-complete world-action expert for RLBench Put.

The target is the frozen encoder's observed front/wrist latent change at
t + 16 source frames (clamped at episode end).  Dense transition/tail samples
ensure that actual release and post-release states are represented.  No
closed-loop gate, official validation, sealed test, reward, or simulator task
state is read.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


TASK = "put_umbrella_in_umbrella_stand"


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("rlbench_action_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import action adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route_latent_actions(payload, adapter) -> np.ndarray:
    poses = np.asarray(payload["ee_pose"], np.float32)
    gripper = np.asarray(payload["gripper"], np.float32)
    values = []
    for index in range(len(poses)):
        nxt = min(index + 1, len(poses) - 1)
        absolute = np.concatenate((poses[nxt], [gripper[nxt]])).astype(np.float32)
        values.append(adapter.absolute_action_to_latent(absolute, poses[index]))
    return np.asarray(values, np.float32)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SparseDualViewDeltaExpert(nn.Module):
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        target_dim: int,
        width: int = 64,
        experts: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= experts:
            raise ValueError("top_k must be within expert count")
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.visual = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.action = nn.Sequential(
            nn.Linear(action_dim, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(width * 2, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.router = nn.Linear(width, experts)
        self.expert_w1 = nn.Parameter(torch.empty(experts, width, width))
        self.expert_b1 = nn.Parameter(torch.zeros(experts, width))
        self.expert_w2 = nn.Parameter(torch.empty(experts, width, width))
        self.expert_b2 = nn.Parameter(torch.zeros(experts, width))
        nn.init.xavier_uniform_(self.expert_w1)
        nn.init.xavier_uniform_(self.expert_w2)
        self.delta = nn.Linear(width, target_dim)
        self.phase = nn.Linear(width, 3)
        self.release = nn.Linear(width, 1)

    def forward(
        self, visual: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        value = self.fusion(torch.cat((self.visual(visual), self.action(actions)), dim=-1))
        logits = self.router(value)
        top_values, top_indices = logits.topk(self.top_k, dim=-1)
        weights = top_values.softmax(dim=-1)
        hidden = F.silu(
            torch.einsum("bi,eoi->beo", value, self.expert_w1)
            + self.expert_b1[None]
        )
        outputs = (
            torch.einsum("bei,eoi->beo", hidden, self.expert_w2)
            + self.expert_b2[None]
        )
        selected = outputs.gather(
            1, top_indices[..., None].expand(-1, -1, value.shape[-1])
        )
        routed = value + (selected * weights[..., None]).sum(dim=1)
        probabilities = logits.softmax(dim=-1)
        balance = (probabilities.mean(dim=0) ** 2).sum()
        return (
            self.delta(routed),
            self.phase(routed),
            self.release(routed).squeeze(-1),
            top_indices,
            balance,
        )


def transition_indices(actions: np.ndarray) -> tuple[int, int]:
    gripper = actions[:, 6]
    closed = np.flatnonzero(gripper < 0.5)
    close_at = int(closed[0]) if len(closed) else len(gripper)
    opened = np.flatnonzero(
        (np.arange(len(gripper)) > close_at) & (gripper >= 0.5)
    )
    release_at = int(opened[0]) if len(opened) else len(gripper)
    return close_at, release_at


def build_split(
    manifest: dict,
    split: str,
    feature_root: Path,
    route_root: Path,
    adapter,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    temporal = manifest["temporal_contract"]
    horizon = int(temporal["horizon"])
    interval = int(temporal["frame_interval"])
    future_span = horizon * interval
    action_mean = np.asarray(
        manifest["normalization"]["train"]["action_mean"], np.float32
    )
    action_std = np.asarray(
        manifest["normalization"]["train"]["action_std"], np.float32
    )
    visuals, action_chunks, targets, phases, releases = [], [], [], [], []
    episodes = [
        row for row in manifest["episodes"]
        if row["task"] == TASK and row["split"] == split
    ]
    for row in episodes:
        feature_path = (
            feature_root / TASK / f"variation_{int(row['variation'])}"
            / f"episode_{int(row['episode_index']):03d}.npy"
        )
        features = np.asarray(np.load(feature_path, mmap_mode="r"), np.float32)
        if features.ndim != 3 or features.shape[1] != 2:
            raise ValueError(f"invalid dual-view cache: {feature_path} {features.shape}")
        episode_path = (
            route_root / TASK / f"variation{int(row['variation'])}"
            / f"episode{int(row['episode_index'])}.npz"
        )
        with np.load(episode_path, allow_pickle=False) as payload:
            actions = route_latent_actions(payload, adapter)
        if len(actions) != len(features):
            raise ValueError(f"feature/action length mismatch: {episode_path}")
        close_at, release_at = transition_indices(actions)
        # Retain broad strided coverage, but sample grasp/release transitions
        # and the short post-release tail densely.  Phase1088 dropped this
        # entire tail by requiring t+16 to exist.
        selected_timesteps = set(range(0, len(features), stride))
        selected_timesteps.update(range(max(0, close_at - 8), min(len(features), close_at + 8)))
        selected_timesteps.update(
            range(max(0, release_at - future_span - 4), len(features))
        )
        for timestep in sorted(selected_timesteps):
            future = min(timestep + future_span, len(features) - 1)
            current = features[timestep]
            initial_delta = current - features[0]
            visuals.append(np.concatenate((current.reshape(-1), initial_delta.reshape(-1))))
            indices = np.minimum(
                timestep + np.arange(horizon) * interval, len(actions) - 1
            )
            normalized_actions = (actions[indices] - action_mean) / action_std
            action_chunks.append(normalized_actions.reshape(-1))
            targets.append((features[future] - current).reshape(-1))
            phases.append(0 if timestep < close_at else 1 if timestep < release_at else 2)
            releases.append(float(timestep < release_at <= future))
    if not visuals:
        raise RuntimeError(f"no {split} samples")
    return tuple(
        np.asarray(value, dtype=dtype)
        for value, dtype in (
            (visuals, np.float32),
            (action_chunks, np.float32),
            (targets, np.float32),
            (phases, np.int64),
            (releases, np.float32),
        )
    )


def balanced_accuracy(expected: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    values = []
    for label in range(classes):
        mask = expected == label
        if np.any(mask):
            values.append(float(np.mean(predicted[mask] == label)))
    return float(np.mean(values)) if values else 0.0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    target_scale: torch.Tensor,
    release_threshold: float,
) -> dict:
    model.eval()
    predicted_delta, expected_delta = [], []
    predicted_phase, expected_phase = [], []
    release_probability, expected_release = [], []
    route_counts = np.zeros(model.experts, np.int64)
    for visual, actions, target, phase, release in loader:
        delta, phase_logits, release_logits, routes, _ = model(visual, actions)
        predicted_delta.append((delta * target_scale).cpu())
        expected_delta.append((target * target_scale).cpu())
        predicted_phase.append(phase_logits.argmax(dim=-1).cpu())
        expected_phase.append(phase.cpu())
        release_probability.append(torch.sigmoid(release_logits).cpu())
        expected_release.append(release.cpu())
        for index in routes.cpu().numpy().reshape(-1):
            route_counts[int(index)] += 1
    pred_delta = torch.cat(predicted_delta)
    true_delta = torch.cat(expected_delta)
    delta_mae = float((pred_delta - true_delta).abs().mean())
    zero_mae = float(true_delta.abs().mean())
    cosine = float(F.cosine_similarity(pred_delta, true_delta, dim=-1).mean())
    phase_true = torch.cat(expected_phase).numpy()
    phase_pred = torch.cat(predicted_phase).numpy()
    phase_balanced = balanced_accuracy(phase_true, phase_pred, 3)
    release_true = torch.cat(expected_release).numpy() >= 0.5
    release_prob = torch.cat(release_probability).numpy()
    release_pred = release_prob >= release_threshold
    positive_recall = float(np.mean(release_pred[release_true])) if np.any(release_true) else 0.0
    negative_recall = float(np.mean(~release_pred[~release_true])) if np.any(~release_true) else 0.0
    release_balanced = 0.5 * (positive_recall + negative_recall)
    precision = float(
        np.sum(release_pred & release_true) / max(1, np.sum(release_pred))
    )
    return {
        "samples": int(len(phase_true)),
        "future_delta_mae": delta_mae,
        "zero_delta_mae": zero_mae,
        "future_delta_gain": zero_mae - delta_mae,
        "future_delta_cosine": cosine,
        "phase_balanced_accuracy": phase_balanced,
        "release_balanced_accuracy": release_balanced,
        "release_precision": precision,
        "release_positive_recall": positive_recall,
        "release_negative_recall": negative_recall,
        "route_counts": route_counts.tolist(),
        "selection_score": (
            delta_mae / max(zero_mae, 1e-8)
            + 0.25 * (1.0 - phase_balanced)
            + 0.25 * (1.0 - release_balanced)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--action-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260929)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    manifest = json.loads(args.manifest.read_text())
    contract = manifest["offline_split_contract"]
    if contract.get("official_validation_used") is not False:
        raise RuntimeError("training manifest used official validation")
    if contract.get("sealed_test_used") is not False:
        raise RuntimeError("training manifest used sealed test")
    adapter = load_adapter(args.action_adapter)
    train = build_split(
        manifest, "train", args.feature_cache_root, args.route_root, adapter, args.stride
    )
    heldout = build_split(
        manifest, "val", args.feature_cache_root, args.route_root, adapter, args.stride
    )

    visual_mean = train[0].mean(axis=0)
    visual_scale = train[0].std(axis=0).clip(1e-3)
    action_mean = train[1].mean(axis=0)
    action_scale = train[1].std(axis=0).clip(1e-3)
    target_scale_np = train[2].std(axis=0).clip(1e-3)

    def tensors(values):
        visual = (values[0] - visual_mean) / visual_scale
        actions = (values[1] - action_mean) / action_scale
        target = values[2] / target_scale_np
        return tuple(torch.from_numpy(x) for x in (visual, actions, target, values[3], values[4]))

    train_tensors = tensors(train)
    heldout_tensors = tensors(heldout)
    combo = train[3] * 2 + (train[4] >= 0.5).astype(np.int64)
    counts = np.bincount(combo, minlength=6)
    sample_weights = np.asarray([1.0 / counts[x] for x in combo], np.float64)
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights), len(sample_weights), replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        TensorDataset(*train_tensors), batch_size=args.batch_size, sampler=sampler
    )
    heldout_loader = DataLoader(
        TensorDataset(*heldout_tensors), batch_size=args.batch_size, shuffle=False
    )
    model = SparseDualViewDeltaExpert(
        train[0].shape[1], train[1].shape[1], train[2].shape[1],
        args.width, args.experts, args.top_k,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    positive = float(np.sum(train[4] >= 0.5))
    negative = float(len(train[4]) - positive)
    release_weight = torch.tensor(negative / max(positive, 1.0))
    target_scale = torch.from_numpy(target_scale_np)
    iterator = iter(train_loader)
    best = float("inf")
    history = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        try:
            visual, actions, target, phase, release = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            visual, actions, target, phase, release = next(iterator)
        prediction, phase_logits, release_logits, _, balance = model(visual, actions)
        regression = F.smooth_l1_loss(prediction, target)
        cosine = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
        phase_loss = F.cross_entropy(phase_logits, phase)
        release_loss = F.binary_cross_entropy_with_logits(
            release_logits, release, pos_weight=release_weight
        )
        loss = regression + 0.20 * cosine + 0.25 * phase_loss + 0.25 * release_loss + 0.01 * balance
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, heldout_loader, target_scale, 0.5)
            row = {"step": step, "train_loss": float(loss), **metrics}
            history.append(row)
            print(json.dumps(row), flush=True)
            payload = {
                "schema": "sparseroute-wam.rlbench-put-dualview-delta-expert.v2",
                "task": TASK,
                "source_split": "train_0_63",
                "selection_split": "offline_selection_64_71",
                "official_validation_used": False,
                "sealed_test_used": False,
                "simulator_privileged_state_used": False,
                "target": "stop-gradient frozen-encoder route-RGB latent delta at min(t+16,last)",
                "tail_complete": True,
                "dense_transition_sampling": True,
                "manifest": str(args.manifest.resolve()),
                "manifest_sha256": sha256(args.manifest),
                "feature_cache_root": str(args.feature_cache_root.resolve()),
                "route_root": str(args.route_root.resolve()),
                "config": {
                    "input_dim": train[0].shape[1],
                    "action_dim": train[1].shape[1],
                    "target_dim": train[2].shape[1],
                    "width": args.width,
                    "experts": args.experts,
                    "top_k": args.top_k,
                    "stride": args.stride,
                    "future_span_frames": 16,
                },
                "normalization": {
                    "visual_mean": torch.from_numpy(visual_mean),
                    "visual_scale": torch.from_numpy(visual_scale),
                    "action_mean": torch.from_numpy(action_mean),
                    "action_scale": torch.from_numpy(action_scale),
                    "target_scale": target_scale,
                },
                "state_dict": model.state_dict(),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "history": history,
                "seed": args.seed,
            }
            temporary = args.output_dir / "expert_latest.pt.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, args.output_dir / "expert_latest.pt")
            if metrics["selection_score"] < best:
                best = float(metrics["selection_score"])
                temporary = args.output_dir / "expert_best.pt.tmp"
                torch.save(payload, temporary)
                os.replace(temporary, args.output_dir / "expert_best.pt")

    summary = {
        "schema": "sparseroute-wam.rlbench-phase1098-put-route-tail-training.v1",
        "task": TASK,
        "train_samples": len(train[0]),
        "selection_samples": len(heldout[0]),
        "best_selection_score": best,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "history": history,
        "wall_seconds": time.monotonic() - started,
        "official_validation_used": False,
        "sealed_test_used": False,
        "simulator_privileged_state_used": False,
        "tail_complete": True,
        "dense_transition_sampling": True,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
