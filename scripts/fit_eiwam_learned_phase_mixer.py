#!/usr/bin/env python3
"""Fit a tiny train-only phase classifier and phase-conditioned action mixer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fit_eiwam_per_dimension_mixer import apply_member, metrics
from fit_eiwam_phase_conditioned_mixer import fit_weights
from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


class PhaseMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, classes: int = 5) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def internal_val_episode(name: str) -> bool:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5 == 0


def serialize(model: PhaseMLP) -> list[dict]:
    rows = []
    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            rows.append({
                "weight": layer.weight.detach().cpu().tolist(),
                "bias": layer.bias.detach().cpu().tolist(),
                "activation": "gelu" if layer is not model.layers[-1] else "identity",
            })
    return rows


def score(row: dict) -> tuple:
    return (
        row["episode_pass_0.08rad_2mm"],
        row["window_pass_0.08rad_2mm"],
        -row["native_joint_mae"],
        -row["native_gripper_mae"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--state-calibration", type=Path, required=True)
    parser.add_argument("--plan-calibration", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-windows", type=int, default=131072)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_payload = load_torch(args.base_checkpoint)
    adapter_payload = load_torch(args.adapter_checkpoint)
    if EmbodimentIsolatedSparseRouteWAM.file_sha256(args.base_checkpoint) != adapter_payload["base_checkpoint_sha256"]:
        raise ValueError("adapter/base checkpoint SHA256 mismatch")
    policy = EmbodimentIsolatedSparseRouteWAM(
        build_backbone(base_payload), **adapter_payload["ei_config"]
    )
    policy.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
    policy.to(device).eval()
    state_payload = json.loads(args.state_calibration.read_text(encoding="utf-8"))
    plan_payload = json.loads(args.plan_calibration.read_text(encoding="utf-8"))
    if state_payload.get("fit_split") != "train" or plan_payload.get("fit_split") != "train":
        raise ValueError("mixer inputs must be train-only calibrations")
    state_member = state_payload["selected"]
    plan_member = plan_payload["selected"]

    dataset = RoboChallengeARX5Dataset.from_manifest(
        args.manifest, split="train", tasks=[args.task],
        feature_cache_root=args.feature_cache_root, feature_cache_mmap=True,
        available_cache_only=True, state_mode="calibrated-derived",
        max_windows=args.max_windows,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    action_mean = torch.tensor(dataset.normalizer.action_mean, device=device)
    action_std = torch.tensor(dataset.normalizer.action_std, device=device)
    state_mean = torch.tensor(dataset.normalizer.state_mean, device=device)
    state_std = torch.tensor(dataset.normalizer.state_std, device=device)
    contexts, state_rows, plan_rows, targets, labels = [], [], [], [], []
    names: list[str] = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            context = policy.encode_arx5_context(batch)
            anchor = policy.arx5_action_anchor(context).reshape(
                context.shape[0], policy.horizon, policy.latent_action_dim
            )
            native_plan = policy.arx5_action_codec.decode(anchor) * action_std + action_mean
            native_state = batch["robot_state"] * state_std + state_mean
            contexts.append(context.cpu())
            state_rows.append(apply_member(state_member, native_plan, native_state).cpu())
            plan_rows.append(apply_member(plan_member, native_plan, native_state).cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            labels.append(batch["phase_labels"][:, 0].long().cpu())
            names.extend(raw["episode_name"])

    features = torch.cat(contexts).float()
    state = torch.cat(state_rows).float()
    plan = torch.cat(plan_rows).float()
    target = torch.cat(targets).float()
    labels = torch.cat(labels).long()
    internal_val = torch.tensor([internal_val_episode(name) for name in names])
    train_mask = ~internal_val
    train_indices = train_mask.nonzero(as_tuple=False).flatten()
    val_indices = internal_val.nonzero(as_tuple=False).flatten()
    val_names = [names[index] for index in val_indices.tolist()]
    phase_classes = 5

    def normalize(mask):
        mean = features[mask].mean(dim=0)
        std = features[mask].std(dim=0).clamp_min(1e-6)
        return mean, std, (features - mean) / std

    def train_epoch(model, normalized, indices, optimizer, generator, class_weights):
        permutation = indices[torch.randperm(indices.numel(), generator=generator)]
        model.train()
        for start in range(0, permutation.numel(), 2048):
            index = permutation[start : start + 2048]
            logits = model(normalized[index].to(device))
            loss = F.cross_entropy(
                logits, labels[index].to(device), weight=class_weights.to(device)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    mean, std, normalized = normalize(train_mask)
    counts = torch.bincount(labels[train_mask], minlength=phase_classes).float().clamp_min(1)
    class_weights = counts.sum() / (phase_classes * counts)
    configs = (
        {"name": "phase_h16", "hidden": 16, "seed": 20261001},
        {"name": "phase_h32", "hidden": 32, "seed": 20261002},
    )
    candidates = []
    for config in configs:
        torch.manual_seed(config["seed"])
        model = PhaseMLP(features.shape[1], config["hidden"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        generator = torch.Generator().manual_seed(config["seed"])
        best = None
        for epoch in range(1, args.epochs + 1):
            train_epoch(
                model, normalized, train_indices, optimizer, generator, class_weights
            )
            if epoch % 5 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    predicted = model(normalized.to(device)).argmax(dim=-1).cpu()
                weights = fit_weights(
                    state, plan, target, predicted, train_mask, phase_classes
                )
                estimate = (
                    weights[predicted[internal_val]] * state[internal_val]
                    + (1.0 - weights[predicted[internal_val]]) * plan[internal_val]
                )
                row = metrics(estimate.numpy(), target[internal_val].numpy(), val_names)
                row["phase_accuracy"] = float(
                    (predicted[internal_val] == labels[internal_val]).float().mean()
                )
                row["epoch"] = epoch
                if best is None or score(row) > score(best):
                    best = row
        assert best is not None
        candidates.append({**config, **best})

    selected = max(candidates, key=score)
    full_mask = torch.ones_like(train_mask, dtype=torch.bool)
    full_mean, full_std, full_normalized = normalize(full_mask)
    full_counts = torch.bincount(labels, minlength=phase_classes).float().clamp_min(1)
    full_class_weights = full_counts.sum() / (phase_classes * full_counts)
    torch.manual_seed(selected["seed"])
    model = PhaseMLP(features.shape[1], selected["hidden"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    generator = torch.Generator().manual_seed(selected["seed"])
    all_indices = torch.arange(features.shape[0])
    for _ in range(selected["epoch"]):
        train_epoch(
            model, full_normalized, all_indices, optimizer, generator, full_class_weights
        )
    model.eval()
    with torch.no_grad():
        predicted = model(full_normalized.to(device)).argmax(dim=-1).cpu()
    weights = fit_weights(state, plan, target, predicted, full_mask, phase_classes)
    payload = {
        "schema": "sparseroute-wam.arx5-learned-phase-mixer.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "windows": int(target.shape[0]),
        "phase_prediction_accuracy": float((predicted == labels).float().mean()),
        "candidates": candidates,
        "selected": {
            "name": "learned_context_phase_per_dimension_mixer",
            "type": "phase_conditioned_mixed_action",
            "phase_state_weights": weights.tolist(),
            "members": [state_member, plan_member],
            "phase_classifier": {
                "feature_names": ["eiwam_context_776"],
                "feature_mean": full_mean.tolist(),
                "feature_std": full_std.tolist(),
                "layers": serialize(model),
            },
            "selection_metrics": selected,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "phase_prediction_accuracy": payload["phase_prediction_accuracy"],
        "selection_metrics": selected,
        "phase_state_weights": weights.tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
