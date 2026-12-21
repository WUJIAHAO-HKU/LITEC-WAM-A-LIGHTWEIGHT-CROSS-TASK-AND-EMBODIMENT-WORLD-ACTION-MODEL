#!/usr/bin/env python3
"""Fit a tiny train-only state-conditioned gripper residual head."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fit_eiwam_gripper_calibration import candidate_metrics, score
from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, max(hidden // 2, 8)),
            nn.GELU(),
            nn.Linear(max(hidden // 2, 8), 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


def internal_val_episode(name: str) -> bool:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5 == 0


def serialize_mlp(model: ResidualMLP) -> list[dict]:
    rows = []
    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            rows.append(
                {
                    "weight": layer.weight.detach().cpu().tolist(),
                    "bias": layer.bias.detach().cpu().tolist(),
                    "activation": "gelu" if layer is not model.layers[-1] else "identity",
                }
            )
    return rows


@torch.no_grad()
def predict(
    model: ResidualMLP,
    normalized_features: torch.Tensor,
    base: torch.Tensor,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    return (base + model(normalized_features)).clamp(minimum, maximum)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-windows", type=int, default=65536)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--candidate-names", nargs="+", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_payload = load_torch(args.base_checkpoint)
    adapter_payload = load_torch(args.adapter_checkpoint)
    expected_sha = adapter_payload["base_checkpoint_sha256"]
    actual_sha = EmbodimentIsolatedSparseRouteWAM.file_sha256(args.base_checkpoint)
    if actual_sha != expected_sha:
        raise ValueError("adapter/base checkpoint SHA256 mismatch")
    policy = EmbodimentIsolatedSparseRouteWAM(
        build_backbone(base_payload), **adapter_payload["ei_config"]
    )
    policy.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
    policy.to(device).eval()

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
    feature_rows = []
    targets = []
    currents = []
    predictions = []
    episode_names: list[str] = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            context = policy.encode_arx5_context(batch)
            anchor = policy.arx5_action_anchor(context).reshape(
                context.shape[0], policy.horizon, policy.latent_action_dim
            )
            normalized = policy.arx5_action_codec.decode(anchor)
            native_prediction = normalized * action_std + action_mean
            native_state = batch["robot_state"] * state_std + state_mean
            first = native_prediction[:, 0]
            current = native_state[:, -1, 12]
            feature_rows.append(torch.cat((first, native_state[:, -1]), dim=-1).cpu())
            predictions.append(first[:, 6].cpu())
            currents.append(current.cpu())
            targets.append(batch["future_actions_raw"][:, 0, 6].cpu())
            episode_names.extend(raw["episode_name"])

    features = torch.cat(feature_rows).float()
    model_prediction = torch.cat(predictions).float()
    current_gripper = torch.cat(currents).float()
    target = torch.cat(targets).float()
    internal_val = torch.tensor([internal_val_episode(x) for x in episode_names])
    train_mask = ~internal_val
    if not train_mask.any() or not internal_val.any():
        raise RuntimeError("train-internal episode split is empty")
    feature_mean = features[train_mask].mean(dim=0)
    feature_std = features[train_mask].std(dim=0).clamp_min(1e-6)
    normalized_features = (features - feature_mean) / feature_std
    minimum = float(target[train_mask].min())
    maximum = float(target[train_mask].max())
    train_indices = train_mask.nonzero(as_tuple=False).flatten()
    val_indices = internal_val.nonzero(as_tuple=False).flatten()
    val_names = [episode_names[index] for index in val_indices.tolist()]

    configs = (
        {"name": "current_h32_w4", "base": "current_gripper", "hidden": 32, "transition_weight": 4.0, "seed": 20260961},
        {"name": "current_h64_w8", "base": "current_gripper", "hidden": 64, "transition_weight": 8.0, "seed": 20260962},
        {"name": "prediction_h32_w4", "base": "model_prediction", "hidden": 32, "transition_weight": 4.0, "seed": 20260963},
    )
    if args.candidate_names is not None:
        requested = set(args.candidate_names)
        configs = tuple(config for config in configs if config["name"] in requested)
        if len(configs) != len(requested):
            missing = requested - {config["name"] for config in configs}
            raise ValueError(f"unknown candidate names: {sorted(missing)}")
    candidates = []
    for config in configs:
        torch.manual_seed(config["seed"])
        model = ResidualMLP(features.shape[1], config["hidden"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        best = None
        best_state = None
        best_epoch = None
        for epoch in range(1, args.epochs + 1):
            permutation = train_indices[torch.randperm(train_indices.numel(), generator=generator)]
            model.train()
            for start in range(0, permutation.numel(), 2048):
                index = permutation[start : start + 2048]
                xb = normalized_features[index].to(device)
                yb = target[index].to(device)
                current_b = current_gripper[index].to(device)
                prediction_b = model_prediction[index].to(device)
                base_b = current_b if config["base"] == "current_gripper" else prediction_b
                estimate = base_b + model(xb)
                transition = (yb - current_b).abs() > 0.001
                weight = torch.where(
                    transition,
                    torch.full_like(yb, config["transition_weight"]),
                    torch.ones_like(yb),
                )
                loss = (F.smooth_l1_loss(estimate, yb, beta=0.001, reduction="none") * weight).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch % 5 == 0 or epoch == args.epochs:
                model.eval()
                base_val = current_gripper[val_indices] if config["base"] == "current_gripper" else model_prediction[val_indices]
                estimate = predict(
                    model,
                    normalized_features[val_indices].to(device),
                    base_val.to(device),
                    minimum,
                    maximum,
                ).cpu().numpy()
                row = candidate_metrics(estimate, target[val_indices].numpy(), val_names)
                if best is None or score(row) > score(best):
                    best = row
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        assert best is not None and best_state is not None
        # Hyperparameters and epoch are chosen on the train-internal episode split;
        # refit the fixed candidate on every train window before exporting.
        torch.manual_seed(config["seed"])
        model = ResidualMLP(features.shape[1], config["hidden"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        all_indices = torch.arange(features.shape[0])
        for _ in range(best_epoch):
            permutation = all_indices[
                torch.randperm(all_indices.numel(), generator=generator)
            ]
            model.train()
            for start in range(0, permutation.numel(), 2048):
                index = permutation[start : start + 2048]
                xb = normalized_features[index].to(device)
                yb = target[index].to(device)
                current_b = current_gripper[index].to(device)
                prediction_b = model_prediction[index].to(device)
                base_b = current_b if config["base"] == "current_gripper" else prediction_b
                estimate = base_b + model(xb)
                transition = (yb - current_b).abs() > 0.001
                weight = torch.where(
                    transition,
                    torch.full_like(yb, config["transition_weight"]),
                    torch.ones_like(yb),
                )
                loss = (
                    F.smooth_l1_loss(estimate, yb, beta=0.001, reduction="none")
                    * weight
                ).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        candidate = dict(best)
        candidate.update(config)
        candidate["best_epoch"] = best_epoch
        candidate["refit_windows"] = int(features.shape[0])
        candidate["model_state"] = serialize_mlp(model)
        candidates.append(candidate)

    selected = max(candidates, key=score)

    def calibration(row: dict) -> dict:
        return {
            "name": row["name"],
            "type": "state_conditioned_mlp",
            "base": row["base"],
            "feature_names": ["predicted_action_7", "current_native_state_14"],
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "minimum": minimum,
            "maximum": maximum,
            "layers": row["model_state"],
            "selection_metrics": {
                key: value for key, value in row.items() if key != "model_state"
            },
        }

    payload = {
        "schema": "sparseroute-wam.arx5-gripper-residual-mlp.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "windows": int(features.shape[0]),
        "train_windows": int(train_mask.sum()),
        "selection_windows": int(internal_val.sum()),
        "adapter_checkpoint": str(args.adapter_checkpoint.resolve()),
        "candidates": [{k: v for k, v in row.items() if k != "model_state"} for row in candidates],
        "selected": calibration(selected),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for candidate in candidates:
        candidate_payload = {
            "schema": payload["schema"],
            "fit_split": payload["fit_split"],
            "selection_split": payload["selection_split"],
            "task": payload["task"],
            "windows": payload["windows"],
            "adapter_checkpoint": payload["adapter_checkpoint"],
            "selected": calibration(candidate),
        }
        candidate_path = args.output.parent / f"candidate_{candidate['name']}.json"
        candidate_path.write_text(
            json.dumps(candidate_payload, indent=2) + "\n", encoding="utf-8"
        )
    printable = {k: v for k, v in payload.items() if k != "selected"}
    printable["selected"] = payload["selected"]["selection_metrics"]
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
