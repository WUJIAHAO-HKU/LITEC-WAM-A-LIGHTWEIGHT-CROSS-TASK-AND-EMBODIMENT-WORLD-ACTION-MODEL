#!/usr/bin/env python3
"""Train one task-indexed EI-WAM correction route from multiple train-only tasks."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from sparseroute_wam.data import RLBenchNormalizer
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import (
    backbone_fingerprint,
    build_backbone,
    file_sha256,
    load_torch,
)
from train_eiwam_rlbench_corrections import (
    CorrectionDataset,
    atomic_save,
    correction_losses,
    move_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correction-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--holdout-counts", nargs="+", type=int, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--initial-adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-action-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--residual-l2-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser.parse_args()


@torch.no_grad()
def evaluate_multitask(
    model: RLBenchIsolatedSparseRouteWAM,
    loader: DataLoader,
    device: torch.device,
    normalizer: RLBenchNormalizer,
    task_names: dict[int, str],
) -> dict:
    model.eval()
    predictions, targets, task_indices = [], [], []
    for raw in loader:
        batch = move_batch(raw, device)
        context = model.encode_rlbench_context(batch)
        anchor = model._anchor_latent(context, batch["task_index"])
        prediction = model.rlbench_action_codec.decode(anchor)[:, 0]
        predictions.append(prediction.cpu().numpy())
        targets.append(batch["target_action"].cpu().numpy())
        task_indices.append(batch["task_index"].cpu().numpy())
    prediction_normalized = np.concatenate(predictions)
    target_normalized = np.concatenate(targets)
    indices = np.concatenate(task_indices).astype(np.int64)
    prediction = normalizer.denormalize_actions(prediction_normalized)
    target = normalizer.denormalize_actions(target_normalized)
    per_task = {}
    for task_index in sorted(set(indices.tolist())):
        mask = indices == task_index
        normalized_mae = float(
            np.mean(np.abs(prediction_normalized[mask, :6] - target_normalized[mask, :6]))
        )
        gripper_accuracy = float(
            np.mean(
                (prediction_normalized[mask, 6] >= 0.0)
                == (target_normalized[mask, 6] >= 0.5)
            )
        )
        per_task[task_names[task_index]] = {
            "samples": int(mask.sum()),
            "normalized_continuous_mae": normalized_mae,
            "translation_mae_m": float(
                np.mean(np.abs(prediction[mask, :3] - target[mask, :3]))
            ),
            "rotation_vector_mae_rad": float(
                np.mean(np.abs(prediction[mask, 3:6] - target[mask, 3:6]))
            ),
            "gripper_accuracy": gripper_accuracy,
            "selection_score": normalized_mae + 0.25 * (1.0 - gripper_accuracy),
        }
    macro = {
        key: float(np.mean([metrics[key] for metrics in per_task.values()]))
        for key in (
            "normalized_continuous_mae",
            "translation_mae_m",
            "rotation_vector_mae_rad",
            "gripper_accuracy",
            "selection_score",
        )
    }
    return {"samples": int(len(indices)), "macro": macro, "per_task": per_task}


def main() -> None:
    args = parse_args()
    if len(args.correction_manifests) != len(args.holdout_counts):
        raise ValueError("holdout-counts must match correction-manifests")
    if min(args.task_action_rank, args.steps, args.batch_size, args.eval_every) < 1:
        raise ValueError("training sizes and rank must be positive")
    if min(args.holdout_counts) < 1:
        raise ValueError("every task needs at least one train-heldout episode")

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    formal_manifest = json.loads(args.formal_manifest.read_text())
    if formal_manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported formal RLBench manifest")
    formal_sha = file_sha256(args.formal_manifest)
    task_names = [str(item["name"] if isinstance(item, dict) else item) for item in formal_manifest["tasks"]]

    artifacts, task_splits = [], []
    seen_tasks = set()
    for path, holdout_count in zip(args.correction_manifests, args.holdout_counts):
        artifact = json.loads(path.read_text())
        if (
            artifact.get("schema") != "sparseroute-wam.rlbench-train-corrections.v1"
            or artifact.get("source_split") != "train"
            or artifact.get("validation_data_used") is not False
            or artifact.get("test_data_used") is not False
        ):
            raise ValueError(f"correction manifest is not train-only: {path}")
        if artifact.get("formal_manifest_sha256") != formal_sha:
            raise ValueError(f"formal manifest SHA mismatch: {path}")
        task = str(artifact["task"])
        if task in seen_tasks:
            raise ValueError(f"duplicate correction task: {task}")
        seen_tasks.add(task)
        indices = sorted(int(item["episode_index"]) for item in artifact["episodes"])
        if holdout_count >= len(indices):
            raise ValueError(f"holdout consumes all episodes for {task}")
        holdout = set(indices[-holdout_count:])
        train = set(indices) - holdout
        artifacts.append(artifact)
        task_splits.append((path, task, train, holdout))

    initial = load_torch(args.initial_adapter_checkpoint)
    if initial.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
        raise ValueError("unsupported initial RLBench adapter")
    initial_config = dict(initial["ei_config"])
    if int(initial_config.get("task_action_rank", 0)) != 0:
        raise ValueError("multitask correction must expand a checkpoint without a task-action route")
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
    spatial_grid_size = int(initial_config.get("spatial_grid_size", 0))
    if spatial_grid_size <= 0:
        raise ValueError("multitask correction expects the Phase82 spatial checkpoint")

    train_sets, holdout_sets = [], []
    task_index_to_name = {}
    split_records = []
    for path, task, train_indices, holdout_indices in task_splits:
        train_set = CorrectionDataset(path, formal_manifest, train_indices, spatial_grid_size)
        holdout_set = CorrectionDataset(path, formal_manifest, holdout_indices, spatial_grid_size)
        train_sets.append(train_set)
        holdout_sets.append(holdout_set)
        task_index_to_name[train_set.task_index] = task
        split_records.append(
            {
                "task": task,
                "correction_manifest": str(path.resolve()),
                "train_episode_indices": sorted(train_indices),
                "holdout_train_episode_indices": sorted(holdout_indices),
            }
        )
    train_data = ConcatDataset(train_sets)
    holdout_data = ConcatDataset(holdout_sets)
    weights = []
    for dataset in train_sets:
        weights.extend([1.0 / len(dataset)] * len(dataset))
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(train_data),
        replacement=True,
        generator=generator,
    )
    train_loader = DataLoader(
        train_data,
        batch_size=min(args.batch_size, len(train_data)),
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    holdout_loader = DataLoader(
        holdout_data,
        batch_size=min(args.batch_size, len(holdout_data)),
        shuffle=False,
        num_workers=0,
    )
    normalizer = RLBenchNormalizer.from_dict(formal_manifest["normalization"]["train"])
    baseline = evaluate_multitask(
        model, holdout_loader, device, normalizer, task_index_to_name
    )
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    iterator = iter(train_loader)
    best = float("inf")
    history = [{"step": 0, **baseline}]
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
            "tasks": split_records,
            "balanced_task_sampling": True,
            "source_split": "train",
            "validation_data_used": False,
            "test_data_used": False,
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
            metrics = evaluate_multitask(
                model, holdout_loader, device, normalizer, task_index_to_name
            )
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
            score = float(metrics["macro"]["selection_score"])
            if score < best:
                best = score
                atomic_save(payload, args.output_dir / "adapter_best.pt")

    if backbone_fingerprint(model.backbone) != initial_fingerprint:
        raise RuntimeError("retention violation: shared backbone state changed")
    up = model.rlbench_task_action_up.detach().cpu()
    route_nonzero = {
        task_names[index]: int((up[index] != 0).sum()) for index in range(len(task_names))
    }
    inactive = set(task_names) - seen_tasks
    if any(route_nonzero[task] != 0 for task in inactive):
        raise RuntimeError("task isolation violation: an inactive task-up row changed")
    summary = {
        "schema": "sparseroute-wam.rlbench-multitask-correction-training.v1",
        "formal": True,
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "steps": args.steps,
        "wall_seconds": time.perf_counter() - started,
        "parameter_counts": counts,
        "base_fingerprint_unchanged": True,
        "balanced_task_sampling": True,
        "active_tasks": sorted(seen_tasks),
        "route_nonzero_by_task": route_nonzero,
        "baseline_holdout": baseline,
        "best_macro_selection_score": best,
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
