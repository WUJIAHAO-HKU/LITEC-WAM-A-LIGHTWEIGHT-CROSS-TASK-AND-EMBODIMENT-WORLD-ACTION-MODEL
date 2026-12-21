#!/usr/bin/env python3
"""Fit 5x7 train-only mixer weights using EI-WAM's own predicted phase."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fit_eiwam_per_dimension_mixer import apply_member, metrics, solve_alpha
from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


def internal_val_episode(name: str) -> bool:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5 == 0


def fit_weights(state, plan, target, phase, mask, phase_classes):
    global_weight = solve_alpha(state[mask], plan[mask], target[mask])
    rows = []
    for index in range(phase_classes):
        selected = mask & (phase == index)
        rows.append(
            solve_alpha(state[selected], plan[selected], target[selected])
            if int(selected.sum()) >= 32
            else global_weight
        )
    return torch.stack(rows)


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
    state_rows, plan_rows, targets, phases, true_phases = [], [], [], [], []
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
            world = policy.predict_arx5_world(context, anchor)
            state_rows.append(apply_member(state_member, native_plan, native_state).cpu())
            plan_rows.append(apply_member(plan_member, native_plan, native_state).cpu())
            targets.append(batch["future_actions_raw"][:, 0].cpu())
            phases.append(world["phase_logits"][:, 0].argmax(dim=-1).cpu())
            true_phases.append(batch["phase_labels"][:, 0].cpu())
            names.extend(raw["episode_name"])

    state = torch.cat(state_rows)
    plan = torch.cat(plan_rows)
    target = torch.cat(targets)
    phase = torch.cat(phases)
    true_phase = torch.cat(true_phases)
    internal_val = torch.tensor([internal_val_episode(name) for name in names])
    train_mask = ~internal_val
    phase_classes = 5
    internal_weights = fit_weights(
        state, plan, target, phase, train_mask, phase_classes
    )
    internal_estimate = (
        internal_weights[phase[internal_val]] * state[internal_val]
        + (1.0 - internal_weights[phase[internal_val]]) * plan[internal_val]
    )
    internal_names = [name for name, keep in zip(names, internal_val.tolist()) if keep]
    internal_metrics = metrics(
        internal_estimate.numpy(), target[internal_val].numpy(), internal_names
    )
    full_mask = torch.ones_like(internal_val, dtype=torch.bool)
    weights = fit_weights(state, plan, target, phase, full_mask, phase_classes)
    payload = {
        "schema": "sparseroute-wam.arx5-phase-conditioned-mixer.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": args.task,
        "windows": int(target.shape[0]),
        "phase_prediction_accuracy": float((phase == true_phase).float().mean()),
        "predicted_phase_histogram": torch.bincount(phase, minlength=phase_classes).tolist(),
        "selected": {
            "name": "eiwam_predicted_phase_per_dimension_mixer",
            "type": "phase_conditioned_mixed_action",
            "phase_state_weights": weights.tolist(),
            "members": [state_member, plan_member],
            "selection_metrics": internal_metrics,
            "selection_phase_state_weights": internal_weights.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **payload}, indent=2))


if __name__ == "__main__":
    main()
