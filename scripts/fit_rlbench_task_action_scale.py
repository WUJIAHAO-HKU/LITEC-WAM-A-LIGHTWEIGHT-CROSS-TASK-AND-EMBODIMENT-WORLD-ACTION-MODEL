#!/usr/bin/env python3
"""Select a task-action residual scale using train-heldout correction episodes only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparseroute_wam.data import RLBenchNormalizer
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, file_sha256, load_torch
from train_eiwam_rlbench_corrections import CorrectionDataset, move_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--correction-manifest", type=Path, required=True)
    parser.add_argument("--holdout-episodes", nargs="+", type=int, required=True)
    parser.add_argument(
        "--scales", nargs="+", type=float,
        default=[0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.scales or min(args.scales) < 0.0 or max(args.scales) > 1.0:
        raise ValueError("candidate scales must lie in [0, 1]")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    checkpoint = load_torch(args.adapter_checkpoint)
    if int(checkpoint["ei_config"].get("task_action_rank", 0)) <= 0:
        raise ValueError("checkpoint has no task-action route")
    base_path = Path(checkpoint["base_checkpoint"])
    base_checkpoint = load_torch(base_path)
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(base_checkpoint),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config["task_action_rank"]),
    ).eval()
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    formal = json.loads(args.formal_manifest.read_text())
    dataset = CorrectionDataset(
        args.correction_manifest,
        formal,
        set(args.holdout_episodes),
        int(config.get("spatial_grid_size", 0)),
    )
    loader = DataLoader(dataset, batch_size=min(args.batch_size, len(dataset)), shuffle=False)
    predictions = {float(scale): [] for scale in args.scales}
    targets = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, torch.device("cpu"))
            context = model.encode_rlbench_context(batch)
            base = model._anchor_latent(context, batch["task_index"], task_action_scale=0.0)
            full = model._anchor_latent(context, batch["task_index"], task_action_scale=1.0)
            for scale in predictions:
                decoded = model.rlbench_action_codec.decode(base + scale * (full - base))[:, 0]
                predictions[scale].append(decoded.numpy())
            targets.append(batch["target_action"].numpy())
    target_normalized = np.concatenate(targets)
    normalizer = RLBenchNormalizer.from_dict(formal["normalization"]["train"])
    target = normalizer.denormalize_actions(target_normalized)
    rows = []
    for scale in sorted(predictions):
        prediction_normalized = np.concatenate(predictions[scale])
        prediction = normalizer.denormalize_actions(prediction_normalized)
        normalized_mae = float(
            np.mean(np.abs(prediction_normalized[:, :6] - target_normalized[:, :6]))
        )
        gripper_accuracy = float(
            np.mean(
                (prediction_normalized[:, 6] >= 0.0)
                == (target_normalized[:, 6] >= 0.5)
            )
        )
        rows.append(
            {
                "scale": scale,
                "samples": int(len(target)),
                "normalized_continuous_mae": normalized_mae,
                "translation_mae_m": float(
                    np.mean(np.abs(prediction[:, :3] - target[:, :3]))
                ),
                "rotation_vector_mae_rad": float(
                    np.mean(np.abs(prediction[:, 3:6] - target[:, 3:6]))
                ),
                "gripper_accuracy": gripper_accuracy,
                "selection_score": normalized_mae + 0.25 * (1.0 - gripper_accuracy),
            }
        )
    selected = min(rows, key=lambda row: (row["selection_score"], row["scale"]))
    artifact = {
        "schema": "sparseroute-wam.rlbench-task-action-scale.v1",
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "adapter_checkpoint": str(args.adapter_checkpoint.resolve()),
        "adapter_checkpoint_sha256": file_sha256(args.adapter_checkpoint),
        "correction_manifest": str(args.correction_manifest.resolve()),
        "correction_manifest_sha256": file_sha256(args.correction_manifest),
        "holdout_train_episode_indices": sorted(set(args.holdout_episodes)),
        "selected_scale": selected["scale"],
        "selected_metrics": selected,
        "candidates": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
