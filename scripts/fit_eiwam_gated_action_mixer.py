#!/usr/bin/env python3
"""Fit a tiny train-only dynamic gate between two frozen action residual heads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fit_eiwam_per_dimension_mixer import (
    apply_member,
    internal_val_episode,
    metrics,
    solve_alpha,
)
from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


class GateMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, initial_alpha: torch.Tensor) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 7),
        )
        nn.init.zeros_(self.layers[-1].weight)
        initial_alpha = initial_alpha.clamp(1e-4, 1.0 - 1e-4)
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.logit(initial_alpha))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.layers(features))


def serialize(model: GateMLP) -> list[dict]:
    rows = []
    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            rows.append({
                "weight": layer.weight.detach().cpu().tolist(),
                "bias": layer.bias.detach().cpu().tolist(),
                "activation": "gelu" if layer is not model.layers[-1] else "sigmoid",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--state-calibration", type=Path, required=True)
    parser.add_argument("--plan-calibration", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-windows", type=int, default=262144)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--tail-fraction", type=float, default=0.0)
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
        raise ValueError("gate inputs must be train-only calibrations")
    state_member = state_payload["selected"]
    plan_member = plan_payload["selected"]

    dataset = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split="train",
        tasks=[args.task],
        feature_cache_root=args.feature_cache_root,
        feature_cache_mmap=True,
        available_cache_only=True,
        state_mode="calibrated-derived",
        max_windows=args.max_windows,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    action_mean = torch.tensor(dataset.normalizer.action_mean, device=device)
    action_std = torch.tensor(dataset.normalizer.action_std, device=device)
    state_mean = torch.tensor(dataset.normalizer.state_mean, device=device)
    state_std = torch.tensor(dataset.normalizer.state_std, device=device)
    features = []
    state_rows = []
    plan_rows = []
    targets = []
    names: list[str] = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            context = policy.encode_arx5_context(batch)
            anchor = policy.arx5_action_anchor(context).reshape(
                context.shape[0], policy.horizon, policy.latent_action_dim
            )
            normalized = policy.arx5_action_codec.decode(anchor)
            native_plan = normalized * action_std + action_mean
            native_state = batch["robot_state"] * state_std + state_mean
            pieces = (context, native_plan.flatten(1), native_state.flatten(1)) if args.include_context else (
                native_plan.flatten(1), native_state.flatten(1)
            )
            features.append(torch.cat(pieces, dim=-1).cpu())
            state_rows.append(apply_member(state_member, native_plan, native_state).cpu())
            plan_rows.append(apply_member(plan_member, native_plan, native_state).cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            names.extend(raw["episode_name"])

    features = torch.cat(features).float()
    state_prediction = torch.cat(state_rows).float()
    plan_prediction = torch.cat(plan_rows).float()
    target = torch.cat(targets).float()
    internal_val = torch.tensor([internal_val_episode(name) for name in names])
    train_mask = ~internal_val
    train_indices = train_mask.nonzero(as_tuple=False).flatten()
    val_indices = internal_val.nonzero(as_tuple=False).flatten()
    val_names = [names[index] for index in val_indices.tolist()]
    feature_mean = features[train_mask].mean(dim=0)
    feature_std = features[train_mask].std(dim=0).clamp_min(1e-6)
    normalized_features = (features - feature_mean) / feature_std
    initial_alpha = solve_alpha(
        state_prediction[train_mask], plan_prediction[train_mask], target[train_mask]
    )
    thresholds = torch.tensor([0.08] * 6 + [0.002])
    configs = (
        (
            {"name": "context_h16_reg1e1", "hidden": 16, "regularization": 1e-1, "seed": 20260991},
            {"name": "context_h32_reg1e1", "hidden": 32, "regularization": 1e-1, "seed": 20260992},
            {"name": "context_h32_reg1e2", "hidden": 32, "regularization": 1e-2, "seed": 20260993},
        )
        if args.include_context
        else (
            {"name": "h32_reg1e2", "hidden": 32, "regularization": 1e-2, "seed": 20260981},
            {"name": "h64_reg1e2", "hidden": 64, "regularization": 1e-2, "seed": 20260982},
            {"name": "h64_reg1e3", "hidden": 64, "regularization": 1e-3, "seed": 20260983},
        )
    )

    def train_epoch(model, optimizer, indices, generator, regularization, anchor_alpha):
        permutation = indices[torch.randperm(indices.numel(), generator=generator)]
        model.train()
        for start in range(0, permutation.numel(), 2048):
            index = permutation[start : start + 2048]
            alpha = model(normalized_features[index].to(device))
            state = state_prediction[index].to(device)
            plan = plan_prediction[index].to(device)
            estimate = alpha * state + (1.0 - alpha) * plan
            ratio = (estimate - target[index].to(device)).abs() / thresholds.to(device)
            component = F.smooth_l1_loss(
                ratio, torch.zeros_like(ratio), beta=0.25, reduction="none"
            ).mean(dim=-1)
            margin = F.relu(ratio.max(dim=-1).values - 0.75).square()
            data_loss = component + 0.5 * margin
            if args.tail_fraction > 0.0:
                count = max(1, int(round(data_loss.numel() * args.tail_fraction)))
                data_loss = torch.topk(data_loss, count).values.mean()
            else:
                data_loss = data_loss.mean()
            regularizer = (alpha - anchor_alpha.to(device)).square().mean()
            loss = data_loss + regularization * regularizer
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    candidates = []
    for config in configs:
        torch.manual_seed(config["seed"])
        model = GateMLP(features.shape[1], config["hidden"], initial_alpha).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        best = None
        best_epoch = None
        for epoch in range(1, args.epochs + 1):
            train_epoch(
                model, optimizer, train_indices, generator,
                config["regularization"], initial_alpha,
            )
            if epoch % 5 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    alpha = model(normalized_features[val_indices].to(device)).cpu()
                    estimate = (
                        alpha * state_prediction[val_indices]
                        + (1.0 - alpha) * plan_prediction[val_indices]
                    )
                row = metrics(estimate.numpy(), target[val_indices].numpy(), val_names)
                score = (
                    row["episode_pass_0.08rad_2mm"],
                    row["window_pass_0.08rad_2mm"],
                    -row["native_joint_mae"],
                    -row["native_gripper_mae"],
                )
                if best is None or score > best[0]:
                    best = (score, row)
                    best_epoch = epoch
        assert best is not None and best_epoch is not None

        full_alpha = solve_alpha(state_prediction, plan_prediction, target)
        torch.manual_seed(config["seed"])
        model = GateMLP(features.shape[1], config["hidden"], full_alpha).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        all_indices = torch.arange(features.shape[0])
        for _ in range(best_epoch):
            train_epoch(
                model, optimizer, all_indices, generator,
                config["regularization"], full_alpha,
            )
        row = dict(best[1])
        row.update(config)
        row["best_epoch"] = best_epoch
        row["layers"] = serialize(model)
        candidates.append(row)

    selected = max(candidates, key=lambda row: (
        row["episode_pass_0.08rad_2mm"], row["window_pass_0.08rad_2mm"],
        -row["native_joint_mae"], -row["native_gripper_mae"],
    ))
    payload = {
        "schema": "sparseroute-wam.arx5-gated-mixed-action.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "windows": int(target.shape[0]),
        "selected": {
            "name": selected["name"],
            "type": "gated_mixed_action",
            "feature_names": (
                ["eiwam_context_776", "predicted_action_plan_8x7", "native_state_history_5x14"]
                if args.include_context
                else ["predicted_action_plan_8x7", "native_state_history_5x14"]
            ),
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "layers": selected["layers"],
            "members": [state_member, plan_member],
            "selection_metrics": {
                key: value for key, value in selected.items() if key != "layers"
            },
        },
        "candidates": [
            {key: value for key, value in row.items() if key != "layers"}
            for row in candidates
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **payload["selected"]["selection_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
