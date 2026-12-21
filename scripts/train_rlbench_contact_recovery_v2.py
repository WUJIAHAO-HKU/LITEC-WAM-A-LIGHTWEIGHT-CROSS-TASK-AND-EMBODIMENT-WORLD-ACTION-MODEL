#!/usr/bin/env python3
"""Train the tiny task-routed EI-WAM contact-recovery adapter."""

from __future__ import annotations

import argparse
import hashlib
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
from sparseroute_wam.models import (
    RLBenchContactRecoveryAdapter,
    RLBenchIsolatedSparseRouteWAM,
)
from train_eiwam_arx5 import backbone_fingerprint, build_backbone, load_torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


class ContactRecoveryDataset(Dataset):
    def __init__(
        self,
        manifests: list[Path],
        formal_manifest: dict,
        episode_indices: set[int],
        spatial_grid_size: int,
    ) -> None:
        self.normalizer = RLBenchNormalizer.from_dict(
            formal_manifest["normalization"]["train"]
        )
        self.spatial_grid_size = int(spatial_grid_size)
        task_names = list(formal_manifest["tasks"])
        payloads: list[dict[str, np.ndarray]] = []
        for manifest_path in manifests:
            artifact = json.loads(manifest_path.read_text())
            if artifact.get("schema") not in {
                "sparseroute-wam.rlbench-contact-recovery.v3",
                "sparseroute-wam.rlbench-contact-regrasp.v4",
            }:
                raise ValueError(f"unsupported recovery manifest: {manifest_path}")
            if (
                artifact.get("source_split") != "train"
                or artifact.get("validation_data_used") is not False
                or artifact.get("test_data_used") is not False
            ):
                raise ValueError("contact recovery requires train-only data")
            task = str(artifact["task"])
            if task not in task_names:
                raise ValueError(f"unknown recovery task: {task}")
            task_index = task_names.index(task)
            for record in artifact["episodes"]:
                episode_index = int(record["episode_index"])
                if episode_index not in episode_indices:
                    continue
                if episode_index > 63 or record.get("split") != "train":
                    raise ValueError("recovery dataset crossed the 0-63 train boundary")
                path = manifest_path.parent / record["payload"]
                with np.load(path, allow_pickle=False) as data:
                    item = {key: np.asarray(data[key]) for key in data.files}
                count = len(item["target_latent"])
                item["task_index"] = np.full(count, task_index, dtype=np.int64)
                item["episode_index"] = np.full(count, episode_index, dtype=np.int64)
                payloads.append(item)
        if not payloads:
            raise RuntimeError("contact-recovery split has no samples")
        keys = (
            "context_front", "context_wrist", "robot_state", "target_latent",
            "target_recovery_sequence",
            "nominal_latent", "route_features", "phase_label",
            "recovery_required", "task_index", "episode_index",
        )
        self.data = {
            key: np.concatenate([item[key] for item in payloads]) for key in keys
        }

    def __len__(self) -> int:
        return int(len(self.data["target_latent"]))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        front = torch.from_numpy(
            np.asarray(self.data["context_front"][index], dtype=np.uint8).copy()
        ).permute(0, 3, 1, 2).float()
        wrist = torch.from_numpy(
            np.asarray(self.data["context_wrist"][index], dtype=np.uint8).copy()
        ).permute(0, 3, 1, 2).float()
        views = torch.stack((front, wrist), dim=1).reshape(
            -1, 3, front.shape[-2], front.shape[-1]
        )
        spatial = F.interpolate(
            views,
            size=(self.spatial_grid_size, self.spatial_grid_size),
            mode="bilinear",
            align_corners=False,
        ).reshape(
            front.shape[0], 2, 3,
            self.spatial_grid_size, self.spatial_grid_size,
        )
        state = self.normalizer.normalize_states(
            np.asarray(self.data["robot_state"][index], dtype=np.float32).copy()
        )
        return {
            "context_rgb": front.div(127.5).sub(1.0),
            "context_wrist": wrist.div(127.5).sub(1.0),
            "context_spatial": spatial.div(127.5).sub(1.0),
            "robot_state": torch.from_numpy(state),
            "target_action": torch.from_numpy(
                np.asarray(self.data["target_latent"][index], dtype=np.float32).copy()
            ),
            "target_recovery_sequence": torch.from_numpy(
                np.asarray(
                    self.data["target_recovery_sequence"][index], dtype=np.float32
                ).copy()
            ),
            "nominal_action": torch.from_numpy(
                np.asarray(self.data["nominal_latent"][index], dtype=np.float32).copy()
            ),
            "route_features": torch.from_numpy(
                np.asarray(self.data["route_features"][index], dtype=np.float32).copy()
            ),
            "phase_label": torch.tensor(
                int(self.data["phase_label"][index]), dtype=torch.long
            ),
            "recovery_required": torch.tensor(
                float(self.data["recovery_required"][index]), dtype=torch.float32
            ),
            "task_index": torch.tensor(
                int(self.data["task_index"][index]), dtype=torch.long
            ),
            "episode_index": torch.tensor(
                int(self.data["episode_index"][index]), dtype=torch.long
            ),
        }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def forward_recovery(
    ei_model: RLBenchIsolatedSparseRouteWAM,
    recovery: RLBenchContactRecoveryAdapter,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        context = ei_model.encode_rlbench_context(batch)
    return recovery(
        context,
        batch["nominal_action"],
        batch["route_features"],
        batch["task_index"],
    )


def losses(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    negative_residual_weight: float,
) -> dict[str, torch.Tensor]:
    target = batch["target_action"]
    target_sequence = batch["target_recovery_sequence"][..., :6]
    positive = batch["recovery_required"]
    positive_count = positive.sum().clamp_min(1.0)
    translation = F.smooth_l1_loss(
        output["recovery_action_sequence"][..., :3] / 0.04,
        target_sequence[..., :3] / 0.04,
        reduction="none",
    ).mean(dim=(-1, -2))
    rotation = F.smooth_l1_loss(
        output["recovery_action_sequence"][..., 3:6] / 0.15,
        target_sequence[..., 3:6] / 0.15,
        reduction="none",
    ).mean(dim=(-1, -2))
    continuous = ((translation + 0.5 * rotation) * positive).sum() / positive_count
    if bool(output.get("sequence_gripper", False)):
        gripper_per_sample = F.binary_cross_entropy_with_logits(
            output["gripper_logits_sequence"],
            batch["target_recovery_sequence"][..., 6],
            reduction="none",
        ).mean(dim=-1)
        gripper = (
            gripper_per_sample * positive
        ).sum() / positive_count
    else:
        gripper = F.binary_cross_entropy_with_logits(
            output["gripper_logit"], target[:, 6]
        )
    phase = F.cross_entropy(output["phase_logits"], batch["phase_label"])
    confidence = F.binary_cross_entropy_with_logits(
        output["recovery_logit"], positive
    )
    negative = 1.0 - positive
    residual_scale = output["continuous_residual"].new_tensor(
        [0.03, 0.03, 0.03, 0.15, 0.15, 0.15]
    )
    negative_residual = (
        (output["continuous_residual_sequence"] / residual_scale)
        .square().mean(dim=(-1, -2)) * negative
    ).sum() / negative.sum().clamp_min(1.0)
    total = (
        continuous + 1.0 * gripper + 0.20 * phase + 0.50 * confidence
        + float(negative_residual_weight) * negative_residual
    )
    return {
        "total": total,
        "continuous": continuous,
        "gripper": gripper,
        "phase": phase,
        "confidence": confidence,
        "negative_residual": negative_residual,
    }


@torch.no_grad()
def evaluate(
    ei_model: RLBenchIsolatedSparseRouteWAM,
    recovery: RLBenchContactRecoveryAdapter,
    loader: DataLoader,
    device: torch.device,
    task_names: tuple[str, ...],
) -> dict[str, object]:
    ei_model.eval()
    recovery.eval()
    outputs: list[dict[str, np.ndarray]] = []
    for raw in loader:
        batch = move_batch(raw, device)
        output = forward_recovery(ei_model, recovery, batch)
        outputs.append({
            "prediction": output["corrected_action"].cpu().numpy(),
            "prediction_sequence": output["recovery_action_sequence"].cpu().numpy(),
            "prediction_gripper_sequence": (
                output["gripper_logits_sequence"] >= 0.0
            ).cpu().numpy(),
            "target": batch["target_action"].cpu().numpy(),
            "target_sequence": batch["target_recovery_sequence"].cpu().numpy(),
            "phase": output["phase_logits"].argmax(dim=-1).cpu().numpy(),
            "phase_target": batch["phase_label"].cpu().numpy(),
            "recovery": (output["recovery_logit"] >= 0.0).cpu().numpy(),
            "recovery_probability": torch.sigmoid(
                output["recovery_logit"]
            ).cpu().numpy(),
            "recovery_target": batch["recovery_required"].cpu().numpy() >= 0.5,
            "task": batch["task_index"].cpu().numpy(),
        })
    prediction = np.concatenate([item["prediction"] for item in outputs])
    prediction_sequence = np.concatenate(
        [item["prediction_sequence"] for item in outputs]
    )
    target = np.concatenate([item["target"] for item in outputs])
    target_sequence = np.concatenate([item["target_sequence"] for item in outputs])
    prediction_gripper_sequence = np.concatenate(
        [item["prediction_gripper_sequence"] for item in outputs]
    )
    target_gripper_sequence = target_sequence[..., 6] >= 0.5
    prediction_gripper = prediction[:, 6] >= 0.0
    target_gripper = target[:, 6] >= 0.5
    phase = np.concatenate([item["phase"] for item in outputs])
    phase_target = np.concatenate([item["phase_target"] for item in outputs])
    recovery_prediction = np.concatenate([item["recovery"] for item in outputs])
    recovery_probability = np.concatenate(
        [item["recovery_probability"] for item in outputs]
    )
    recovery_target = np.concatenate([item["recovery_target"] for item in outputs])
    task_index = np.concatenate([item["task"] for item in outputs])
    positive = recovery_target
    negative = ~recovery_target
    translation_mae = float(np.abs(
        prediction_sequence[positive, :, :3] - target_sequence[positive, :, :3]
    ).mean())
    rotation_mae = float(np.abs(
        prediction_sequence[positive, :, 3:6] - target_sequence[positive, :, 3:6]
    ).mean())
    recovery_accuracy = float(np.mean(recovery_prediction == recovery_target))
    false_positive_rate = float(
        np.mean(recovery_prediction[negative]) if np.any(negative) else 0.0
    )
    gripper_sequence_accuracy = float(
        np.mean(
            prediction_gripper_sequence[positive]
            == target_gripper_sequence[positive]
        )
        if np.any(positive) else 1.0
    )
    metrics = {
        "samples": int(len(target)),
        "positive_samples": int(positive.sum()),
        "translation_mae_m": translation_mae,
        "rotation_vector_mae_rad": rotation_mae,
        "gripper_accuracy": float(np.mean(prediction_gripper == target_gripper)),
        "phase_accuracy": float(np.mean(phase == phase_target)),
        "recovery_accuracy": recovery_accuracy,
        "recovery_false_positive_rate": false_positive_rate,
    }
    if recovery.sequence_gripper:
        metrics["gripper_sequence_accuracy"] = gripper_sequence_accuracy
    metrics["selection_score"] = float(
        translation_mae / 0.03
        + 0.5 * rotation_mae / 0.15
        + 0.25 * (1.0 - recovery_accuracy)
        + 0.25 * false_positive_rate
        + (0.25 * (1.0 - gripper_sequence_accuracy) if recovery.sequence_gripper else 0.0)
    )
    per_task = {}
    for index in sorted(np.unique(task_index).astype(int).tolist()):
        mask = task_index == index
        task_positive = positive[mask]
        task_negative = negative[mask]
        task_prediction = prediction[mask]
        task_target = target[mask]
        task_recovery_prediction = recovery_prediction[mask]
        task_recovery_target = recovery_target[mask]
        task_translation_mae = float(
            np.abs(
                task_prediction[task_positive, :3]
                - task_target[task_positive, :3]
            ).mean()
        )
        task_rotation_mae = float(
            np.abs(
                task_prediction[task_positive, 3:6]
                - task_target[task_positive, 3:6]
            ).mean()
        )
        task_recovery_accuracy = float(
            np.mean(task_recovery_prediction == task_recovery_target)
        )
        task_false_positive_rate = float(
            np.mean(task_recovery_prediction[task_negative])
            if np.any(task_negative) else 0.0
        )
        task_gripper_sequence_accuracy = float(
            np.mean(
                prediction_gripper_sequence[mask][task_positive]
                == target_gripper_sequence[mask][task_positive]
            )
            if np.any(task_positive) else 1.0
        )
        task_score = float(
            task_translation_mae / 0.03
            + 0.5 * task_rotation_mae / 0.15
            + 0.25 * (1.0 - task_recovery_accuracy)
            + 0.25 * task_false_positive_rate
            + (
                0.25 * (1.0 - task_gripper_sequence_accuracy)
                if recovery.sequence_gripper else 0.0
            )
        )
        per_task[task_names[index]] = {
            "samples": int(mask.sum()),
            "positive_samples": int(task_positive.sum()),
            "translation_mae_m": task_translation_mae,
            "rotation_vector_mae_rad": task_rotation_mae,
            "gripper_accuracy": float(
                np.mean(prediction_gripper[mask] == target_gripper[mask])
            ),
            "phase_accuracy": float(np.mean(phase[mask] == phase_target[mask])),
            "recovery_accuracy": task_recovery_accuracy,
            "recovery_false_positive_rate": task_false_positive_rate,
            "selection_score": task_score,
        }
        if recovery.sequence_gripper:
            per_task[task_names[index]]["gripper_sequence_accuracy"] = (
                task_gripper_sequence_accuracy
            )
    metrics["per_task"] = per_task
    metrics["worst_task_selection_score"] = float(
        max(item["selection_score"] for item in per_task.values())
    )
    threshold_metrics = {}
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
        threshold_prediction = recovery_probability >= threshold
        threshold_metrics[f"{threshold:.2f}"] = {
            "accuracy": float(np.mean(threshold_prediction == recovery_target)),
            "positive_recall": float(
                np.mean(threshold_prediction[positive])
                if np.any(positive) else 0.0
            ),
            "false_positive_rate": float(
                np.mean(threshold_prediction[negative])
                if np.any(negative) else 0.0
            ),
        }
    metrics["recovery_threshold_metrics"] = threshold_metrics
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correction-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--initial-adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-episodes", nargs="+", type=int, default=list(range(56, 64)))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--recovery-horizon", type=int, default=3)
    parser.add_argument("--sequence-gripper", action="store_true")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--negative-residual-weight", type=float, default=5.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260907)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    formal = json.loads(args.formal_manifest.read_text())
    if formal.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported formal RLBench manifest")
    manifest_hash = file_sha256(args.formal_manifest)
    all_episode_indices: set[int] = set()
    tasks: list[str] = []
    for path in args.correction_manifests:
        artifact = json.loads(path.read_text())
        if artifact.get("formal_manifest_sha256") != manifest_hash:
            raise ValueError(f"formal manifest hash mismatch: {path}")
        all_episode_indices.update(int(item["episode_index"]) for item in artifact["episodes"])
        tasks.append(str(artifact["task"]))
    holdout = set(args.holdout_episodes)
    if not holdout or not holdout < all_episode_indices or max(all_episode_indices) > 63:
        raise ValueError("holdout must be a strict subset of train episodes 0-63")
    train_indices = all_episode_indices - holdout

    initial = load_torch(args.initial_adapter_checkpoint)
    if initial.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported initial EI-WAM adapter")
    config = dict(initial["ei_config"])
    base_path = Path(initial["base_checkpoint"])
    base_checkpoint = load_torch(base_path)
    backbone = build_backbone(base_checkpoint)
    backbone_before = backbone_fingerprint(backbone)
    ei_model = RLBenchIsolatedSparseRouteWAM(
        backbone,
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config.get("task_action_rank", 0)),
    ).to(device)
    ei_model.load_adapter_state_dict(initial["adapter"], strict=True)
    ei_model.eval()
    for parameter in ei_model.parameters():
        parameter.requires_grad_(False)

    recovery = RLBenchContactRecoveryAdapter(
        ei_model.hidden,
        task_count=int(config["rlbench_tasks"]),
        rank=args.rank,
        phase_classes=int(config["phase_classes"]),
        recovery_horizon=args.recovery_horizon,
        sequence_gripper=args.sequence_gripper,
        max_translation_residual_m=0.04,
    ).to(device)
    spatial_grid_size = int(config.get("spatial_grid_size", 0))
    if spatial_grid_size <= 0:
        raise ValueError("contact recovery requires a spatial EI-WAM checkpoint")
    train_data = ContactRecoveryDataset(
        args.correction_manifests, formal, train_indices, spatial_grid_size
    )
    holdout_data = ContactRecoveryDataset(
        args.correction_manifests, formal, holdout, spatial_grid_size
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=min(args.batch_size, len(train_data)),
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    holdout_loader = DataLoader(
        holdout_data,
        batch_size=min(args.batch_size, len(holdout_data)),
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        recovery.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    task_names = tuple(str(task) for task in formal["tasks"])
    baseline = evaluate(ei_model, recovery, holdout_loader, device, task_names)
    history = [{"step": 0, **baseline}]
    best = float(baseline["selection_score"])
    iterator = iter(train_loader)
    started = time.perf_counter()
    template = {
        "schema": "sparseroute-wam.rlbench-contact-recovery-adapter.v2",
        "formal": True,
        "protocol": "RLBench MT15_V1 train-only 0-63",
        "validation_data_used": False,
        "test_data_used": False,
        "tasks": sorted(set(tasks)),
        "initial_adapter_checkpoint": str(args.initial_adapter_checkpoint.resolve()),
        "initial_adapter_sha256": file_sha256(args.initial_adapter_checkpoint),
        "formal_manifest": str(args.formal_manifest.resolve()),
        "formal_manifest_sha256": manifest_hash,
        "train_episode_indices": sorted(train_indices),
        "holdout_train_episode_indices": sorted(holdout),
        "recovery_config": {
            "context_dim": ei_model.hidden,
            "task_count": int(config["rlbench_tasks"]),
            "route_feature_dim": 6,
            "rank": args.rank,
            "recovery_horizon": args.recovery_horizon,
            "sequence_gripper": args.sequence_gripper,
            "phase_classes": int(config["phase_classes"]),
            "max_translation_residual_m": 0.04,
            "max_rotation_residual_rad": 0.15,
        },
        "parameter_counts": recovery.parameter_counts(),
        "retention_contract": "frozen shared body and frozen embodiment adapter",
    }
    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        recovery.train()
        optimizer.zero_grad(set_to_none=True)
        output = forward_recovery(ei_model, recovery, batch)
        loss = losses(
            output, batch,
            negative_residual_weight=args.negative_residual_weight,
        )
        loss["total"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(recovery.parameters(), 5.0)
        if any(parameter.grad is not None for parameter in ei_model.parameters()):
            raise RuntimeError("retention violation: frozen EI-WAM received a gradient")
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(
                ei_model, recovery, holdout_loader, device, task_names
            )
            row = {
                "step": step,
                **{f"train_{name}": float(value) for name, value in loss.items()},
                "gradient_norm": float(gradient_norm),
                **metrics,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            payload = {
                **template,
                "recovery_adapter": {
                    key: value.detach().cpu()
                    for key, value in recovery.state_dict().items()
                },
                "step": step,
                "history": history,
            }
            atomic_save(payload, args.output_dir / "adapter_latest.pt")
            if metrics["selection_score"] < best:
                best = float(metrics["selection_score"])
                atomic_save(payload, args.output_dir / "adapter_best.pt")

    if backbone_fingerprint(ei_model.backbone) != backbone_before:
        raise RuntimeError("retention violation: shared backbone changed")
    summary = {
        "schema": "sparseroute-wam.rlbench-contact-recovery-training.v2",
        "formal": True,
        "validation_data_used": False,
        "test_data_used": False,
        "wall_seconds": time.perf_counter() - started,
        "steps": args.steps,
        "tasks": sorted(set(tasks)),
        "parameter_counts": recovery.parameter_counts(),
        "base_fingerprint_unchanged": True,
        "baseline_holdout": baseline,
        "best_selection_score": best,
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
