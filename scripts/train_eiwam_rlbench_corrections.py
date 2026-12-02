#!/usr/bin/env python3
"""Train a task-isolated EI-WAM action residual on train-only corrections."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sparseroute_wam.data import RLBenchNormalizer
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import (
    backbone_fingerprint,
    build_backbone,
    file_sha256,
    load_torch,
)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


class CorrectionDataset(Dataset):
    def __init__(
        self,
        correction_manifest: Path,
        formal_manifest: dict,
        episode_indices: set[int],
        spatial_grid_size: int,
    ) -> None:
        artifact = json.loads(correction_manifest.read_text())
        if artifact.get("schema") != "sparseroute-wam.rlbench-train-corrections.v1":
            raise ValueError("unsupported RLBench correction manifest")
        if (
            artifact.get("source_split") != "train"
            or artifact.get("validation_data_used") is not False
            or artifact.get("test_data_used") is not False
        ):
            raise ValueError("correction training requires train-only data")
        self.task = str(artifact["task"])
        self.task_index = formal_manifest["tasks"].index(self.task)
        self.normalizer = RLBenchNormalizer.from_dict(
            formal_manifest["normalization"]["train"]
        )
        self.spatial_grid_size = int(spatial_grid_size)
        payloads = []
        for record in artifact["episodes"]:
            if int(record["episode_index"]) not in episode_indices:
                continue
            path = correction_manifest.parent / record["payload"]
            with np.load(path, allow_pickle=False) as data:
                payloads.append({key: np.asarray(data[key]) for key in data.files})
        if not payloads:
            raise RuntimeError("correction split has no samples")
        keys = (
            "context_front", "context_wrist", "robot_state", "target_latent",
            "source_frame",
        )
        self.data = {key: np.concatenate([item[key] for item in payloads]) for key in keys}

    def __len__(self) -> int:
        return int(len(self.data["target_latent"]))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        front_uint8 = np.asarray(self.data["context_front"][index], dtype=np.uint8)
        wrist_uint8 = np.asarray(self.data["context_wrist"][index], dtype=np.uint8)
        front = torch.from_numpy(front_uint8.copy()).permute(0, 3, 1, 2).float()
        wrist = torch.from_numpy(wrist_uint8.copy()).permute(0, 3, 1, 2).float()
        normalized_front = front.div(127.5).sub(1.0)
        normalized_wrist = wrist.div(127.5).sub(1.0)
        views = torch.stack((front, wrist), dim=1).reshape(
            -1, 3, front.shape[-2], front.shape[-1]
        )
        spatial = F.interpolate(
            views,
            size=(self.spatial_grid_size, self.spatial_grid_size),
            mode="bilinear",
            align_corners=False,
        ).reshape(front.shape[0], 2, 3, self.spatial_grid_size, self.spatial_grid_size)
        spatial = spatial.div(127.5).sub(1.0)
        state = self.normalizer.normalize_states(
            np.asarray(self.data["robot_state"][index], dtype=np.float32).copy()
        )
        target = self.normalizer.normalize_actions(
            np.asarray(self.data["target_latent"][index], dtype=np.float32).copy()
        )
        return {
            "context_rgb": normalized_front,
            "context_wrist": normalized_wrist,
            "context_spatial": spatial,
            "robot_state": torch.from_numpy(state),
            "target_action": torch.from_numpy(target),
            "task_index": torch.tensor(self.task_index, dtype=torch.long),
            "source_frame": torch.tensor(
                int(self.data["source_frame"][index]), dtype=torch.long
            ),
        }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def correction_losses(
    model: RLBenchIsolatedSparseRouteWAM,
    batch: dict[str, torch.Tensor],
    residual_l2_weight: float,
) -> dict[str, torch.Tensor]:
    context = model.encode_rlbench_context(batch)
    anchor_latent = model._anchor_latent(context, batch["task_index"])
    prediction = model.rlbench_action_codec.decode(anchor_latent)[:, 0]
    target = batch["target_action"]
    continuous = F.smooth_l1_loss(prediction[:, :6], target[:, :6])
    gripper = F.binary_cross_entropy_with_logits(prediction[:, 6], target[:, 6])
    base_anchor = model.rlbench_action_anchor(context).reshape_as(anchor_latent)
    residual = F.mse_loss(anchor_latent, base_anchor)
    total = continuous + 2.0 * gripper + float(residual_l2_weight) * residual
    return {
        "total": total,
        "continuous": continuous,
        "gripper": gripper,
        "residual_l2": residual,
        "prediction": prediction,
    }


@torch.no_grad()
def evaluate(
    model: RLBenchIsolatedSparseRouteWAM,
    loader: DataLoader,
    device: torch.device,
    normalizer: RLBenchNormalizer,
) -> dict[str, float]:
    model.eval()
    predictions, targets = [], []
    for raw in loader:
        batch = move_batch(raw, device)
        context = model.encode_rlbench_context(batch)
        anchor = model._anchor_latent(context, batch["task_index"])
        prediction = model.rlbench_action_codec.decode(anchor)[:, 0]
        predictions.append(prediction.cpu().numpy())
        targets.append(batch["target_action"].cpu().numpy())
    prediction_normalized = np.concatenate(predictions)
    target_normalized = np.concatenate(targets)
    prediction = normalizer.denormalize_actions(prediction_normalized)
    target = normalizer.denormalize_actions(target_normalized)
    normalized_mae = float(np.mean(np.abs(prediction_normalized[:, :6] - target_normalized[:, :6])))
    gripper_accuracy = float(
        np.mean((prediction_normalized[:, 6] >= 0.0) == (target_normalized[:, 6] >= 0.5))
    )
    return {
        "samples": int(len(target)),
        "normalized_continuous_mae": normalized_mae,
        "translation_mae_m": float(np.mean(np.abs(prediction[:, :3] - target[:, :3]))),
        "rotation_vector_mae_rad": float(np.mean(np.abs(prediction[:, 3:6] - target[:, 3:6]))),
        "gripper_accuracy": gripper_accuracy,
        "selection_score": normalized_mae + 0.25 * (1.0 - gripper_accuracy),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correction-manifest", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--initial-adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-episodes", nargs="+", type=int, default=[8, 9])
    parser.add_argument("--task-action-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--residual-l2-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.task_action_rank, args.steps, args.batch_size, args.eval_every) < 1:
        raise ValueError("training sizes and task-action rank must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    correction_manifest = json.loads(args.correction_manifest.read_text())
    formal_manifest = json.loads(args.formal_manifest.read_text())
    if formal_manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported formal RLBench manifest")
    if correction_manifest.get("formal_manifest_sha256") != file_sha256(args.formal_manifest):
        raise ValueError("correction/formal manifest SHA256 mismatch")
    all_episodes = {int(item["episode_index"]) for item in correction_manifest["episodes"]}
    holdout_episodes = set(args.holdout_episodes)
    if not holdout_episodes or not holdout_episodes < all_episodes:
        raise ValueError("holdout episodes must be a non-empty strict subset")
    train_episodes = all_episodes - holdout_episodes

    initial = load_torch(args.initial_adapter_checkpoint)
    if initial.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported initial RLBench adapter")
    initial_config = dict(initial["ei_config"])
    if int(initial_config.get("task_action_rank", 0)) != 0:
        raise ValueError("correction pilot must expand a checkpoint without task-action route")
    base_path = Path(initial["base_checkpoint"])
    base_checkpoint = load_torch(base_path)
    if file_sha256(base_path) != initial["base_checkpoint_sha256"]:
        raise ValueError("initial adapter/base SHA256 mismatch")
    backbone = build_backbone(base_checkpoint)
    initial_fingerprint = backbone_fingerprint(backbone)
    model = RLBenchIsolatedSparseRouteWAM(
        backbone,
        rlbench_tasks=int(initial_config["rlbench_tasks"]),
        rlbench_state_dim=int(initial_config["rlbench_state_dim"]),
        latent_action_dim=int(initial_config["latent_action_dim"]),
        adapter_rank=int(initial_config["adapter_rank"]),
        phase_classes=int(initial_config["phase_classes"]),
        spatial_grid_size=int(initial_config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(initial_config.get("spatial_encoder_kind", "flat")),
        task_action_rank=args.task_action_rank,
    ).to(device)
    model.load_adapter_state_dict(initial["adapter"], strict=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("rlbench_task_action_"))
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("retention violation: shared backbone is trainable")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("correction route has no trainable parameters")

    spatial_grid_size = int(initial_config.get("spatial_grid_size", 0))
    if spatial_grid_size <= 0:
        raise ValueError("correction training expects the Phase82 spatial checkpoint")
    train_data = CorrectionDataset(
        args.correction_manifest, formal_manifest, train_episodes, spatial_grid_size
    )
    holdout_data = CorrectionDataset(
        args.correction_manifest, formal_manifest, holdout_episodes, spatial_grid_size
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=min(args.batch_size, len(train_data)),
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        generator=generator,
    )
    holdout_loader = DataLoader(
        holdout_data,
        batch_size=min(args.batch_size, len(holdout_data)),
        shuffle=False,
        num_workers=0,
    )
    normalizer = RLBenchNormalizer.from_dict(formal_manifest["normalization"]["train"])
    baseline_metrics = evaluate(model, holdout_loader, device, normalizer)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    iterator = iter(train_loader)
    best = float("inf")
    history = [{"step": 0, **baseline_metrics}]
    counts = model.parameter_counts()
    counts["task_action_trainable"] = int(sum(p.numel() for p in trainable))
    config = dict(initial_config)
    config["task_action_rank"] = args.task_action_rank
    template = {
        "schema": "sparseroute-wam.ei-rlbench-adapter.v1",
        "benchmark_protocol": "RLBench MT15_V1",
        "formal": True,
        "test_data_used": False,
        "validation_data_used": False,
        "ei_config": config,
        "tasks": initial["tasks"],
        "base_checkpoint": str(base_path.resolve()),
        "base_checkpoint_sha256": initial["base_checkpoint_sha256"],
        "base_model_config": base_checkpoint["model_config"],
        "manifest": str(args.formal_manifest.resolve()),
        "parameter_counts": counts,
        "retention_contract": "immutable_shared_backbone_and_task-indexed_action-up-row",
        "correction_training": {
            "task": correction_manifest["task"],
            "source_split": "train",
            "validation_data_used": False,
            "test_data_used": False,
            "correction_manifest": str(args.correction_manifest.resolve()),
            "train_episode_indices": sorted(train_episodes),
            "holdout_train_episode_indices": sorted(holdout_episodes),
            "residual_l2_weight": args.residual_l2_weight,
        },
        "recommended_inference": {"anchor_weight": 1.0, "flow_steps": 12},
    }
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        losses = correction_losses(model, batch, args.residual_l2_weight)
        losses["total"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("retention violation: shared backbone received a gradient")
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, holdout_loader, device, normalizer)
            row = {
                "step": step,
                "train_total": float(losses["total"]),
                "train_continuous": float(losses["continuous"]),
                "train_gripper": float(losses["gripper"]),
                "train_residual_l2": float(losses["residual_l2"]),
                "gradient_norm": float(gradient_norm),
                **metrics,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            payload = {
                **template,
                "adapter": model.adapter_state_dict(),
                "history": history,
                "step": step,
            }
            atomic_save(payload, args.output_dir / "adapter_latest.pt")
            if metrics["selection_score"] < best:
                best = float(metrics["selection_score"])
                atomic_save(payload, args.output_dir / "adapter_best.pt")
    if backbone_fingerprint(model.backbone) != initial_fingerprint:
        raise RuntimeError("retention violation: shared backbone state changed")
    summary = {
        "schema": "sparseroute-wam.rlbench-correction-training.v1",
        "formal": True,
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "steps": args.steps,
        "wall_seconds": time.perf_counter() - started,
        "parameter_counts": counts,
        "base_fingerprint_unchanged": True,
        "baseline_holdout": baseline_metrics,
        "best_selection_score": best,
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
