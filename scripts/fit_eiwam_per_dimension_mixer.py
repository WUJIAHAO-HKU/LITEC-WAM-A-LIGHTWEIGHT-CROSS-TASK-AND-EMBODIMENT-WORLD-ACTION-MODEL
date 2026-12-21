#!/usr/bin/env python3
"""Fit seven train-only coefficients that mix two frozen action residual heads."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


def internal_val_episode(name: str) -> bool:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5 == 0


def mlp(member: dict, features: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(member["feature_mean"], device=features.device, dtype=features.dtype)
    std = torch.tensor(member["feature_std"], device=features.device, dtype=features.dtype)
    hidden = (features - mean) / std
    for layer in member["layers"]:
        weight = torch.tensor(layer["weight"], device=features.device, dtype=hidden.dtype)
        bias = torch.tensor(layer["bias"], device=features.device, dtype=hidden.dtype)
        hidden = F.linear(hidden, weight, bias)
        if layer["activation"] == "gelu":
            hidden = F.gelu(hidden)
        elif layer["activation"] != "identity":
            raise ValueError("unsupported residual activation")
    return hidden


def apply_member(
    member: dict,
    native_plan: torch.Tensor,
    native_state: torch.Tensor,
) -> torch.Tensor:
    if member["type"] == "state_conditioned_action_mlp":
        features = torch.cat((native_plan[:, 0], native_state[:, -1]), dim=-1)
    elif member["type"] == "plan_history_conditioned_action_mlp":
        features = torch.cat((native_plan.flatten(1), native_state.flatten(1)), dim=-1)
    else:
        raise ValueError("per-dimension mixer requires one state and one plan/history head")
    residual = mlp(member, features)
    scale = torch.tensor(member["output_scale"], device=features.device, dtype=features.dtype)
    minimum = torch.tensor(member["minimum"], device=features.device, dtype=features.dtype)
    maximum = torch.tensor(member["maximum"], device=features.device, dtype=features.dtype)
    return torch.maximum(
        torch.minimum(native_plan[:, 0] + residual * scale, maximum), minimum
    )


def metrics(estimate: np.ndarray, target: np.ndarray, names: list[str]) -> dict:
    error = np.abs(estimate - target)
    passed = (error[:, :6] <= 0.08).all(axis=1) & (error[:, 6] <= 0.002)
    grouped = defaultdict(list)
    for name, value in zip(names, passed.tolist()):
        grouped[name].append(value)
    rates = [float(np.mean(values)) for values in grouped.values()]
    return {
        "episode_pass_0.08rad_2mm": float(np.mean(np.asarray(rates) >= 0.95)),
        "window_pass_0.08rad_2mm": float(passed.mean()),
        "native_joint_mae": float(error[:, :6].mean()),
        "native_gripper_mae": float(error[:, 6].mean()),
    }


def solve_alpha(state: torch.Tensor, plan: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    delta = state - plan
    numerator = (delta * (target - plan)).sum(dim=0)
    denominator = delta.square().sum(dim=0).clamp_min(1e-12)
    return (numerator / denominator).clamp(0.0, 1.0)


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
            state_rows.append(apply_member(state_member, native_plan, native_state).cpu())
            plan_rows.append(apply_member(plan_member, native_plan, native_state).cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            names.extend(raw["episode_name"])

    state_prediction = torch.cat(state_rows)
    plan_prediction = torch.cat(plan_rows)
    target = torch.cat(targets)
    internal_val = torch.tensor([internal_val_episode(name) for name in names])
    train_mask = ~internal_val
    alpha_internal = solve_alpha(
        state_prediction[train_mask], plan_prediction[train_mask], target[train_mask]
    )
    internal_estimate = (
        alpha_internal * state_prediction[internal_val]
        + (1.0 - alpha_internal) * plan_prediction[internal_val]
    )
    internal_names = [name for name, keep in zip(names, internal_val.tolist()) if keep]
    internal_metrics = metrics(
        internal_estimate.numpy(), target[internal_val].numpy(), internal_names
    )
    alpha = solve_alpha(state_prediction, plan_prediction, target)
    payload = {
        "schema": "sparseroute-wam.arx5-per-dimension-mixed-action.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "windows": int(target.shape[0]),
        "state_calibration": str(args.state_calibration.resolve()),
        "plan_calibration": str(args.plan_calibration.resolve()),
        "selected": {
            "name": "closed_form_train_per_dimension_mixer",
            "type": "per_dimension_mixed_action",
            "state_weights": alpha.tolist(),
            "members": [state_member, plan_member],
            "selection_metrics": internal_metrics,
            "selection_state_weights": alpha_internal.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **payload["selected"]}, indent=2))


if __name__ == "__main__":
    main()
