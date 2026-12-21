#!/usr/bin/env python3
"""Fit a tiny train-only residual head for all seven ARX5 action dimensions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, output_dim: int = 7) -> None:
        super().__init__()
        middle = max(hidden // 2, 16)
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, middle),
            nn.GELU(),
            nn.Linear(middle, output_dim),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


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


def candidate_metrics(
    estimate: np.ndarray,
    target: np.ndarray,
    episode_names: list[str],
    robot_names: list[str] | None = None,
) -> dict[str, float]:
    error = np.abs(estimate - target)

    def pass_metrics(joint_threshold: float, gripper_threshold: float):
        passed = (error[:, :6] <= joint_threshold).all(axis=1) & (
            error[:, 6] <= gripper_threshold
        )
        grouped = defaultdict(list)
        for name, value in zip(episode_names, passed.tolist()):
            grouped[name].append(value)
        episode_rates = [float(np.mean(values)) for values in grouped.values()]
        return float(passed.mean()), float(np.mean(np.asarray(episode_rates) >= 0.95))

    window, episode = pass_metrics(0.08, 0.002)
    strict_window, strict_episode = pass_metrics(0.05, 0.0005)
    result = {
        "episode_pass_0.08rad_2mm": episode,
        "window_pass_0.08rad_2mm": window,
        "episode_pass_0.05rad_0.5mm": strict_episode,
        "window_pass_0.05rad_0.5mm": strict_window,
        "native_joint_mae": float(error[:, :6].mean()),
        "native_gripper_mae": float(error[:, 6].mean()),
    }
    if robot_names is not None:
        by_robot = {}
        for robot in sorted(set(robot_names)):
            indices = [index for index, name in enumerate(robot_names) if name == robot]
            robot_metrics = candidate_metrics(
                estimate[indices],
                target[indices],
                [episode_names[index] for index in indices],
            )
            by_robot[robot] = robot_metrics["episode_pass_0.08rad_2mm"]
        result["episode_pass_0.08rad_2mm_by_robot"] = by_robot
    return result


def score(row: dict) -> tuple[float, ...]:
    by_robot = row.get("episode_pass_0.08rad_2mm_by_robot", {})
    worst_robot = min(by_robot.values()) if by_robot else row["episode_pass_0.08rad_2mm"]
    return (
        worst_robot,
        row["episode_pass_0.08rad_2mm"],
        row["window_pass_0.08rad_2mm"],
        row["episode_pass_0.05rad_0.5mm"],
        row["window_pass_0.05rad_0.5mm"],
        -row["native_joint_mae"],
        -row["native_gripper_mae"],
    )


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
    parser.add_argument(
        "--feature-mode",
        choices=("current", "plan_history", "context_plan_history"),
        default="current",
    )
    parser.add_argument("--tail-fraction", type=float, default=0.0)
    parser.add_argument("--focus-robot", default=None)
    parser.add_argument("--robot-sampling-multiplier", type=float, default=1.0)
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
    predictions = []
    episode_names: list[str] = []
    robot_names: list[str] = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            context = policy.encode_arx5_context(batch)
            anchor = policy.arx5_action_anchor(context).reshape(
                context.shape[0], policy.horizon, policy.latent_action_dim
            )
            normalized = policy.arx5_action_codec.decode(anchor)
            native_plan = normalized * action_std + action_mean
            native_prediction = native_plan[:, 0]
            native_state = batch["robot_state"] * state_std + state_mean
            if args.feature_mode == "current":
                feature = torch.cat((native_prediction, native_state[:, -1]), dim=-1)
            elif args.feature_mode == "context_plan_history":
                feature = torch.cat(
                    (context, native_plan.flatten(1), native_state.flatten(1)), dim=-1
                )
            else:
                feature = torch.cat(
                    (native_plan.flatten(1), native_state.flatten(1)), dim=-1
                )
            feature_rows.append(feature.cpu())
            predictions.append(native_prediction.cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            episode_names.extend(raw["episode_name"])
            robot_names.extend(raw["robot_id"])

    features = torch.cat(feature_rows).float()
    model_prediction = torch.cat(predictions).float()
    target = torch.cat(targets).float()
    internal_val = torch.tensor([internal_val_episode(name) for name in episode_names])
    train_mask = ~internal_val
    if not train_mask.any() or not internal_val.any():
        raise RuntimeError("train-internal episode split is empty")
    feature_mean = features[train_mask].mean(dim=0)
    feature_std = features[train_mask].std(dim=0).clamp_min(1e-6)
    normalized_features = (features - feature_mean) / feature_std
    residual = target - model_prediction
    thresholds = torch.tensor([0.08] * 6 + [0.002])
    output_scale = residual[train_mask].std(dim=0).clamp_min(thresholds * 0.05)
    minimum = target[train_mask].amin(dim=0)
    maximum = target[train_mask].amax(dim=0)
    train_indices = train_mask.nonzero(as_tuple=False).flatten()
    val_indices = internal_val.nonzero(as_tuple=False).flatten()
    val_names = [episode_names[index] for index in val_indices.tolist()]
    val_robots = [robot_names[index] for index in val_indices.tolist()]
    sample_weights = torch.ones(features.shape[0])
    if args.focus_robot is not None:
        if args.robot_sampling_multiplier <= 0:
            raise ValueError("robot sampling multiplier must be positive")
        sample_weights[torch.tensor([name == args.focus_robot for name in robot_names])] = (
            args.robot_sampling_multiplier
        )

    configs = (
        (
            {"name": "h64_margin05", "hidden": 64, "margin_weight": 0.5, "seed": 20260971},
            {"name": "h128_margin05", "hidden": 128, "margin_weight": 0.5, "seed": 20260972},
            {"name": "h128_margin10", "hidden": 128, "margin_weight": 1.0, "seed": 20260973},
        )
        if args.feature_mode == "current"
        else (
            {"name": "h128_margin05", "hidden": 128, "margin_weight": 0.5, "seed": 20260974},
            {"name": "h256_margin05", "hidden": 256, "margin_weight": 0.5, "seed": 20260975},
            {"name": "h256_margin10", "hidden": 256, "margin_weight": 1.0, "seed": 20260976},
        )
    )
    if args.candidate_names is not None:
        requested = set(args.candidate_names)
        configs = tuple(config for config in configs if config["name"] in requested)
        if len(configs) != len(requested):
            missing = requested - {config["name"] for config in configs}
            raise ValueError(f"unknown candidate names: {sorted(missing)}")

    def fit_epoch(model, optimizer, indices, generator, margin_weight):
        permutation = indices[torch.randperm(indices.numel(), generator=generator)]
        model.train()
        for start in range(0, permutation.numel(), 2048):
            index = permutation[start : start + 2048]
            xb = normalized_features[index].to(device)
            yb = target[index].to(device)
            base = model_prediction[index].to(device)
            estimate = base + model(xb) * output_scale.to(device)
            ratio = (estimate - yb).abs() / thresholds.to(device)
            component = F.smooth_l1_loss(
                ratio, torch.zeros_like(ratio), beta=0.25, reduction="none"
            ).mean(dim=-1)
            margin = F.relu(ratio.max(dim=-1).values - 0.75).square()
            data_loss = component + margin_weight * margin
            if args.tail_fraction > 0.0:
                count = max(1, int(round(data_loss.numel() * args.tail_fraction)))
                data_loss = torch.topk(data_loss, count).values.mean()
            else:
                weights = sample_weights[index].to(device)
                data_loss = (data_loss * weights).sum() / weights.sum()
            loss = data_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    candidates = []
    for config in configs:
        torch.manual_seed(config["seed"])
        model = ResidualMLP(features.shape[1], config["hidden"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        best = None
        best_epoch = None
        best_state = None
        for epoch in range(1, args.epochs + 1):
            fit_epoch(
                model, optimizer, train_indices, generator, config["margin_weight"]
            )
            if epoch % 5 == 0 or epoch == args.epochs:
                model.eval()
                with torch.no_grad():
                    estimate = model_prediction[val_indices].to(device) + model(
                        normalized_features[val_indices].to(device)
                    ) * output_scale.to(device)
                    estimate = torch.maximum(
                        torch.minimum(estimate, maximum.to(device)), minimum.to(device)
                    )
                row = candidate_metrics(
                    estimate.cpu().numpy(),
                    target[val_indices].numpy(),
                    val_names,
                    val_robots,
                )
                if best is None or score(row) > score(best):
                    best = row
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
        assert best is not None and best_epoch is not None and best_state is not None

        torch.manual_seed(config["seed"])
        model = ResidualMLP(features.shape[1], config["hidden"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(config["seed"])
        all_indices = torch.arange(features.shape[0])
        for _ in range(best_epoch):
            fit_epoch(model, optimizer, all_indices, generator, config["margin_weight"])
        candidate = dict(best)
        candidate.update(config)
        candidate["best_epoch"] = best_epoch
        candidate["refit_windows"] = int(features.shape[0])
        candidate["model_state"] = serialize_mlp(model)
        candidates.append(candidate)

    selected = max(candidates, key=score)

    def calibration(row: dict) -> dict:
        calibration_type = (
            "state_conditioned_action_mlp"
            if args.feature_mode == "current"
            else "plan_history_conditioned_action_mlp"
        )
        feature_names = (
            ["predicted_action_7", "current_native_state_14"]
            if args.feature_mode == "current"
            else [
                "eiwam_context_776",
                "predicted_action_plan_8x7",
                "native_state_history_5x14",
            ]
            if args.feature_mode == "context_plan_history"
            else ["predicted_action_plan_8x7", "native_state_history_5x14"]
        )
        return {
            "name": row["name"],
            "type": calibration_type,
            "base": "model_prediction",
            "feature_names": feature_names,
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "output_scale": output_scale.tolist(),
            "minimum": minimum.tolist(),
            "maximum": maximum.tolist(),
            "layers": row["model_state"],
            "selection_metrics": {
                key: value for key, value in row.items() if key != "model_state"
            },
        }

    payload = {
        "schema": "sparseroute-wam.arx5-action-residual-mlp.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "feature_mode": args.feature_mode,
        "windows": int(features.shape[0]),
        "train_windows": int(train_mask.sum()),
        "selection_windows": int(internal_val.sum()),
        "adapter_checkpoint": str(args.adapter_checkpoint.resolve()),
        "focus_robot": args.focus_robot,
        "robot_sampling_multiplier": args.robot_sampling_multiplier,
        "candidates": [
            {key: value for key, value in row.items() if key != "model_state"}
            for row in candidates
        ],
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
            "focus_robot": payload["focus_robot"],
            "robot_sampling_multiplier": payload["robot_sampling_multiplier"],
            "selected": calibration(candidate),
        }
        candidate_path = args.output.parent / f"candidate_{candidate['name']}.json"
        candidate_path.write_text(
            json.dumps(candidate_payload, indent=2) + "\n", encoding="utf-8"
        )
    printable = {key: value for key, value in payload.items() if key != "selected"}
    printable["selected"] = payload["selected"]["selection_metrics"]
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
