#!/usr/bin/env python3
"""Train a shared target-point action head with an exact local pose-response contract.

Only train-source RLBench demonstrations fit the head. The frozen EI-WAM body
and RLBench adapter supply scene/task context and a base action. The head
predicts a residual *target point*; the executed action subtracts the current
EE pose, so a small proprioceptive displacement induces opposite correction.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


class CenteredTargetHead(nn.Module):
    def __init__(self, hidden: int, width: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.net(context)


def frozen_anchor_xyz(model: nn.Module, context: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
    latent = model._anchor_latent(context, task)
    decoded, _ = model._apply_action_tempo(context, model.rlbench_action_codec.decode(latent))
    decoded, _ = model._apply_action_residual(context, decoded)
    decoded, _ = model._apply_goal_residual(context, decoded)
    decoded, _, _ = model._apply_goal_task_route(context, decoded, task)
    decoded, _ = model._apply_isolated_action_residual(context, decoded, task)
    return decoded[:, 0, :3]


def frozen_inputs(model: nn.Module, batch: dict, state_std: torch.Tensor,
                  action_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    states = batch["robot_state"]
    masked = states.clone()
    masked[:, -1, :3] = states[:, -2, :3]
    model_batch = dict(batch)
    model_batch["robot_state"] = masked
    with torch.no_grad():
        context = model.encode_rlbench_context(model_batch).float()
        base = frozen_anchor_xyz(model, context, batch["task_index"]).float()
    # Physical previous-current offset, expressed in normalized action units.
    offset = (states[:, -2, :3] - states[:, -1, :3]) * state_std / action_std
    return context, base, offset


@torch.no_grad()
def evaluate(model: nn.Module, head: nn.Module, loader: DataLoader,
             state_std: torch.Tensor, action_std: torch.Tensor) -> dict:
    head.eval()
    by_task: dict[str, list[tuple[float, float]]] = {}
    n = 0
    head_abs = base_abs = 0.0
    for raw in loader:
        batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in raw.items()}
        context, base, offset = frozen_inputs(model, batch, state_std, action_std)
        predicted = base + head(context) + offset
        target = batch["future_actions"][:, 0, :3]
        original = frozen_anchor_xyz(model, model.encode_rlbench_context(batch), batch["task_index"])
        error = ((predicted - target) * action_std).abs().mean(dim=-1) * 1000
        original_error = ((original - target) * action_std).abs().mean(dim=-1) * 1000
        head_abs += float(error.sum()); base_abs += float(original_error.sum())
        n += len(error)
        for task, new, old in zip(raw["task"], error.cpu().tolist(), original_error.cpu().tolist()):
            by_task.setdefault(str(task), []).append((new, old))
    result = {
        "windows": n,
        "centered_xyz_mae_mm": head_abs / n,
        "original_xyz_mae_mm": base_abs / n,
        "per_task": {
            task: {"windows": len(values),
                   "centered_xyz_mae_mm": sum(v[0] for v in values) / len(values),
                   "original_xyz_mae_mm": sum(v[1] for v in values) / len(values)}
            for task, values in sorted(by_task.items())
        },
    }
    head.train()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--spatial-cache", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--max-val-windows", type=int, default=3000)
    parser.add_argument("--contextual-fraction", type=float, default=0.25)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.max_val_windows) < 1:
        raise ValueError("positive training sizes required")
    if not 0 < args.contextual_fraction < 1:
        raise ValueError("contextual fraction must be in (0,1)")
    torch.set_num_threads(2)
    torch.manual_seed(20260914)
    checkpoint = load_torch(args.adapter)
    base_checkpoint = load_torch(Path(checkpoint["base_checkpoint"]))
    model = make_model(checkpoint, build_backbone(base_checkpoint))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    config = checkpoint["ei_config"]
    data_args = dict(
        feature_cache_root=args.feature_cache,
        spatial_cache_root=args.spatial_cache,
        spatial_grid_size=int(config["spatial_grid_size"]),
        highres_spatial_cache_root=args.highres_spatial_cache,
        highres_query_grid_size=int(config["highres_query_grid_size"]),
    )
    train = RLBenchEIWAMDataset.from_manifest(args.manifest, split="train", **data_args)
    val = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", max_windows=args.max_val_windows, **data_args
    )
    state_std = torch.tensor(train.normalizer.state_std[:3], device="cuda", dtype=torch.float32)
    action_std = torch.tensor(train.normalizer.action_std[:3], device="cuda", dtype=torch.float32)
    weights = train.sampling_weights("task-balanced")
    contextual = torch.tensor([
        train.episodes[window.episode_index].episode_index >= 3000
        for window in train.windows
    ], dtype=torch.bool)
    if not bool(contextual.any()) or not bool((~contextual).any()):
        raise ValueError("both contextual and original train sources are required")
    weights[contextual] *= args.contextual_fraction / weights[contextual].sum()
    weights[~contextual] *= (1 - args.contextual_fraction) / weights[~contextual].sum()
    sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=max(1, args.workers // 2), pin_memory=True)
    head = CenteredTargetHead(model.hidden).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    iterator = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v
                 for k, v in raw.items()}
        context, base, offset = frozen_inputs(model, batch, state_std, action_std)
        predicted = base + head(context) + offset
        target = batch["future_actions"][:, 0, :3]
        loss = F.smooth_l1_loss(predicted, target) + 0.001 * head(context).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, head, val_loader, state_std, action_std)
            row = {"step": step, "train_loss": float(loss.detach()), **metrics}
            history.append(row)
            print(json.dumps(row), flush=True)
            artifact = {
                "schema": "sparseroute-wam.rlbench-centered-target-head.v1",
                "test_data_used": False,
                "adapter_checkpoint": str(args.adapter.resolve()),
                "manifest": str(args.manifest.resolve()),
                "tasks": checkpoint["tasks"],
                "hidden": model.hidden,
                "state_std_xyz": list(train.normalizer.state_std[:3]),
                "action_std_xyz": list(train.normalizer.action_std[:3]),
                "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                "history": history,
                "step": step,
            }
            latest = args.out / "head_latest.pt"
            temp = args.out / "head_latest.pt.tmp"
            torch.save(artifact, temp); os.replace(temp, latest)
            if metrics["centered_xyz_mae_mm"] < best:
                best = metrics["centered_xyz_mae_mm"]
                temp = args.out / "head_best.pt.tmp"
                torch.save(artifact, temp); os.replace(temp, args.out / "head_best.pt")
    (args.out / "summary.json").write_text(json.dumps({
        "schema": "sparseroute-wam.rlbench-centered-target-training.v1",
        "steps": args.steps, "best_val_xyz_mae_mm": best,
        "head_parameters": sum(p.numel() for p in head.parameters()),
        "backbone_frozen": True, "test_data_used": False,
        "history": history,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
