#!/usr/bin/env python3
"""Select a coarse seven-dimensional mixer on validation, leaving test sealed."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fit_eiwam_per_dimension_mixer import apply_member, metrics
from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--state-calibration", type=Path, required=True)
    parser.add_argument("--plan-calibration", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-windows", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--search-batch-size", type=int, default=256)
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
        raise ValueError("mixer components must be fitted only on train")
    state_member = state_payload["selected"]
    plan_member = plan_payload["selected"]

    dataset = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split="val",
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
    state_rows, plan_rows, targets = [], [], []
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
            state_rows.append(apply_member(state_member, native_plan, native_state).cpu())
            plan_rows.append(apply_member(plan_member, native_plan, native_state).cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            names.extend(raw["episode_name"])

    state_prediction = torch.cat(state_rows).to(device)
    plan_prediction = torch.cat(plan_rows).to(device)
    target = torch.cat(targets).to(device)
    episode_names = sorted(set(names))
    episode_lookup = {name: index for index, name in enumerate(episode_names)}
    episode_index = torch.tensor(
        [episode_lookup[name] for name in names], device=device, dtype=torch.long
    )
    episode_sizes = torch.bincount(episode_index, minlength=len(episode_names))
    episode_required = torch.ceil(episode_sizes.float() * 0.95).long()
    thresholds = torch.tensor([0.08] * 6 + [0.002], device=device)
    values = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device)
    candidates = torch.cartesian_prod(*([values] * 7)).reshape(-1, 7)
    best_score = None
    best_weights = None
    best_estimate = None
    with torch.no_grad():
        for start in range(0, candidates.shape[0], args.search_batch_size):
            alpha = candidates[start : start + args.search_batch_size]
            estimate = (
                alpha[:, None, :] * state_prediction[None]
                + (1.0 - alpha[:, None, :]) * plan_prediction[None]
            )
            ratio = (estimate - target[None]).abs() / thresholds
            passed = (ratio <= 1.0).all(dim=-1)
            hits = torch.zeros(
                (alpha.shape[0], len(episode_names)), device=device, dtype=torch.long
            )
            hits.scatter_add_(
                1, episode_index[None].expand(alpha.shape[0], -1), passed.long()
            )
            episode_passes = (hits >= episode_required).sum(dim=-1)
            window_passes = passed.sum(dim=-1)
            mean_ratio = ratio.mean(dim=(1, 2))
            score = (
                episode_passes.double() * 1e9
                + window_passes.double() * 1e4
                - mean_ratio.double()
            )
            local = int(score.argmax())
            value = float(score[local])
            if best_score is None or value > best_score:
                best_score = value
                best_weights = alpha[local].clone()
                best_estimate = estimate[local].clone()

    assert best_weights is not None and best_estimate is not None
    selected_metrics = metrics(
        best_estimate.cpu().numpy(), target.cpu().numpy(), names
    )
    payload = {
        "schema": "sparseroute-wam.arx5-val-selected-dimension-mixer.v1",
        "fit_split": "train",
        "selection_split": "val",
        "test_used": False,
        "task": args.task,
        "windows": int(target.shape[0]),
        "search_space": {"values_per_dimension": values.cpu().tolist(), "candidates": int(candidates.shape[0])},
        "selected": {
            "name": "coarse_val_selected_per_dimension_mixer",
            "type": "per_dimension_mixed_action",
            "state_weights": best_weights.cpu().tolist(),
            "members": [state_member, plan_member],
            "selection_metrics": selected_metrics,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **payload["selected"]}, indent=2))


if __name__ == "__main__":
    main()
