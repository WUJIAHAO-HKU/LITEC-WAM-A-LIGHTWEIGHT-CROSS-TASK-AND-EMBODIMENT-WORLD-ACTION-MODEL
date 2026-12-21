#!/usr/bin/env python3
"""Streaming open-loop evaluation for SparseRoute-WAM checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from sparseroute_wam.data import CalvinNPZDataset, LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.utils import GPUMemoryGuard


def move_batch(raw: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in raw.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-kind", choices=["libero", "calvin"], default="libero")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--max-windows", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument(
        "--initial-windows-only",
        action="store_true",
        help="Evaluate only left-padded episode-start windows.",
    )
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--memory-cap-gib", type=float, default=50.0)
    args = parser.parse_args()
    if min(args.max_windows, args.batch_size, args.flow_steps) < 1:
        raise ValueError("evaluation sizes must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset_class = CalvinNPZDataset if args.dataset_kind == "calvin" else LiberoHDF5Dataset
    data = dataset_class.from_manifest(
        args.manifest,
        split=args.split,
        stride=4,
        **(
            {"initial_window_repeats": 1}
            if args.dataset_kind == "libero" and args.initial_windows_only
            else {}
        ),
    )
    candidate_indices = (
        [
            index
            for index, window in enumerate(data.windows)
            if window.timestep < data.context_frames - 1
        ]
        if args.initial_windows_only
        else list(range(len(data)))
    )
    if not candidate_indices:
        raise RuntimeError("requested evaluation subset is empty")
    evaluation_windows = min(args.max_windows, len(candidate_indices))
    indices = sorted(
        int(candidate_indices[index])
        for index in np.random.default_rng(args.seed).choice(
            len(candidate_indices), size=evaluation_windows, replace=False
        ).tolist()
    )
    loader = DataLoader(
        Subset(data, indices), batch_size=args.batch_size, shuffle=False, num_workers=2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = GPUMemoryGuard(cap_gib=args.memory_cap_gib, warning_gib=min(48.0, args.memory_cap_gib - 1))
    guard.configure()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    model = SparseRouteWAM(
        context_frames=int(config["context_frames"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        hidden=int(config["hidden"]),
        experts=int(config["experts"]),
        top_k=int(config["top_k"]),
        capacity_factor=float(config.get("capacity_factor", 3.0)),
        dispatch_mode=str(config.get("dispatch_mode", "dense_reference")),
        language_mode=str(config.get("language_mode", "hash")),
        language_vocab_size=config.get("language_vocab_size"),
        use_wrist=bool(config.get("use_wrist", False)),
        state_dim=int(config.get("state_dim", 9)),
        action_route_conditioning=bool(config.get("action_route_conditioning", False)),
        gripper_classifier=bool(config.get("gripper_classifier", False)),
        action_history_conditioning=bool(config.get("action_history_conditioning", False)),
    ).to(device)
    incompatible = model.load_compatible_state_dict(checkpoint["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("checkpoint strict load failed")
    model.eval()
    sums: Counter[str] = Counter()
    route_counts: Counter[int] = Counter()
    phase_correct: Counter[int] = Counter()
    phase_total: Counter[int] = Counter()
    samples = 0
    normalizer = data.action_normalizer
    if normalizer is None:
        raise RuntimeError("evaluation requires train-fitted action normalizer")
    mean = torch.tensor(normalizer.mean, device=device)
    std = torch.tensor(normalizer.std, device=device)
    memory = [guard.check("initialized")]
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.inference_mode(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        for raw in loader:
            batch = move_batch(raw, device)
            batch_count = int(batch["future_actions"].shape[0])
            context = model.encode_context(
                batch["context_rgb"],
                batch["robot_state"],
                batch.get("language_features"),
                batch.get("language_tokens"),
                batch.get("language_mask"),
                batch.get("context_wrist") if model.use_wrist else None,
                batch.get("action_history"),
            )
            output = model.predict_world(context, batch["future_actions"])
            sampled = model.sample_actions(context, steps=args.flow_steps)
            target = batch["future_actions"]
            raw_target = batch["future_actions_raw"]
            denormalized = sampled.clone()
            denormalized[..., :6] = sampled[..., :6] * std + mean
            sums["frame_l1"] += float(F.l1_loss(output["future_rgb"], batch["future_rgb"])) * batch_count
            sums["event_bce"] += float(F.binary_cross_entropy_with_logits(output["event_logits"], batch["events"])) * batch_count
            sums["action_flow_loss"] += float(model.action_training_loss(context, target)) * batch_count
            sums["sampled_action_mae_normalized"] += float(F.l1_loss(sampled, target)) * batch_count
            sums["sampled_action_mse_normalized"] += float(F.mse_loss(sampled, target)) * batch_count
            sums["continuous_action_mae_raw"] += float(F.l1_loss(denormalized[..., :6], raw_target[..., :6])) * batch_count
            sums["gripper_sign_accuracy"] += float(((denormalized[..., 6] < 0) == (raw_target[..., 6] < 0)).float().mean()) * batch_count
            sums["gripper_first_sign_accuracy"] += float(
                ((denormalized[:, 0, 6] < 0) == (raw_target[:, 0, 6] < 0)).float().mean()
            ) * batch_count
            sums["gripper_first_predicted_close_rate"] += float(
                (denormalized[:, 0, 6] > 0).float().mean()
            ) * batch_count
            sums["gripper_first_target_close_rate"] += float(
                (raw_target[:, 0, 6] > 0).float().mean()
            ) * batch_count
            gripper_logits = model.gripper_logits(context)
            if gripper_logits is not None:
                close_target = (raw_target[..., 6] > 0).to(gripper_logits.dtype)
                sums["gripper_classifier_bce"] += float(
                    F.binary_cross_entropy_with_logits(gripper_logits, close_target)
                ) * batch_count
                sums["gripper_classifier_accuracy"] += float(
                    ((gripper_logits > 0) == (close_target > 0.5)).float().mean()
                ) * batch_count
            predictions = output["route_logits"].argmax(dim=-1)
            route_counts.update(int(value) for value in predictions.cpu().reshape(-1).tolist())
            if "phase_labels" in batch and output["route_logits"].shape[-1] == 8:
                labels = batch["phase_labels"]
                sums["phase_accuracy"] += float((predictions == labels).float().mean()) * batch_count
                policy_logits = output.get("policy_route_logits")
                if policy_logits is not None:
                    sums["policy_phase_accuracy"] += float(
                        (policy_logits.argmax(dim=-1) == labels).float().mean()
                    ) * batch_count
                for label in range(8):
                    mask = labels == label
                    count = int(mask.sum())
                    phase_total[label] += count
                    phase_correct[label] += int(((predictions == labels) & mask).sum())
            samples += batch_count
    memory.append(guard.check("completed"))
    metrics = {key: value / samples for key, value in sorted(sums.items())}
    phase_names = json.loads(args.manifest.read_text(encoding="utf-8")).get(
        "phase_contract", {}
    ).get("names", [])
    result = {
        "schema": "sparseroute-wam.libero-open-loop-eval.v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_training_steps": int(checkpoint["steps"]),
        "split": args.split,
        "windows": samples,
        "full_split_windows": len(data),
        "sampling": (
            "initial_padded_uniform_without_replacement_seeded"
            if args.initial_windows_only
            else "uniform_without_replacement_seeded"
        ),
        "sampling_seed": args.seed,
        "flow_steps": args.flow_steps,
        "metrics": metrics,
        "route_top1_counts": {str(key): value for key, value in sorted(route_counts.items())},
        "phase_accuracy_by_class": {
            (phase_names[label] if label < len(phase_names) else str(label)): (
                phase_correct[label] / phase_total[label] if phase_total[label] else None
            )
            for label in range(8)
        },
        "phase_support_by_class": {
            (phase_names[label] if label < len(phase_names) else str(label)): phase_total[label]
            for label in range(8)
        },
        "parameter_counts": model.parameter_counts(),
        "strict_load_missing": [],
        "strict_load_unexpected": [],
        "memory": memory,
        "passed": samples == evaluation_windows and all(np.isfinite(list(metrics.values()))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
