#!/usr/bin/env python3
"""Train a tiny frozen-body world-action candidate critic on RLBench train data."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sparseroute_wam.data import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch


class CandidateCritic(nn.Module):
    def __init__(self, hidden: int, horizon: int, latent_dim: int, rank: int = 128):
        super().__init__()
        self.context = nn.Linear(hidden, rank)
        self.world = nn.Linear(hidden, rank)
        self.action = nn.Linear(horizon * latent_dim, rank)
        self.score = nn.Sequential(
            nn.LayerNorm(rank * 3), nn.Linear(rank * 3, rank), nn.SiLU(), nn.Linear(rank, 1)
        )

    def forward(self, context, world, action):
        value = torch.cat((self.context(context), self.world(world), self.action(action.flatten(1))), -1)
        return self.score(value).squeeze(-1)


def move(raw, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}


@torch.no_grad()
def candidates(model, batch, count=7):
    context = model.encode_rlbench_context(batch)
    anchor = model._anchor_latent(context, batch["task_index"])
    values = [anchor]
    blends = (0.90, 0.80, 0.70, 0.60, 0.50, 0.35)
    for blend in blends[: count - 1]:
        sampled = model.rlbench_action_flow.sample(context, steps=12)
        values.append(anchor * blend + sampled * (1.0 - blend))
    latent = torch.stack(values)
    k, b, h, d = latent.shape
    expanded = context.unsqueeze(0).expand(k, -1, -1).reshape(k * b, -1)
    world = model.predict_rlbench_world(expanded, latent.reshape(k * b, h, d))["future_latent"]
    world = world.reshape(k, b, h, -1).mean(2)
    decoded = model.rlbench_action_codec.decode(latent.reshape(k * b, h, d)).reshape(k, b, h, -1)
    return context, latent, world, decoded


def costs(decoded, target):
    continuous = (decoded[:, :, :4, :6] - target[None, :, :4, :6]).abs().mean((2, 3))
    gripper = ((torch.sigmoid(decoded[:, :, :4, 6]) >= 0.5) != (target[None, :, :4, 6] >= 0.5)).float().mean(2)
    return continuous + 0.10 * gripper, continuous


@torch.no_grad()
def evaluate(model, critic, loader, device, max_batches):
    critic.eval(); anchor = chosen = oracle = 0.0; improved = samples = 0
    for batch_index, raw in enumerate(loader):
        if batch_index >= max_batches: break
        torch.manual_seed(20261000 + batch_index)
        batch = move(raw, device)
        context, latent, world, decoded = candidates(model, batch)
        cost, continuous = costs(decoded, batch["future_actions"])
        k, b = cost.shape
        expanded = context.unsqueeze(0).expand(k, -1, -1).reshape(k * b, -1)
        pred = critic(expanded, world.reshape(k * b, -1), latent.reshape(k * b, *latent.shape[2:])).reshape(k, b)
        choice = pred.argmin(0)
        picked = continuous.gather(0, choice[None]).squeeze(0)
        anchor += float(continuous[0].sum()); chosen += float(picked.sum())
        oracle += float(continuous.min(0).values.sum())
        improved += int((picked < continuous[0]).sum()); samples += b
    return {"samples": samples, "anchor_mae4": anchor / samples, "chosen_mae4": chosen / samples,
            "oracle_mae4": oracle / samples, "improved_fraction": improved / samples}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", default="plug_charger_in_power_supply")
    p.add_argument("--steps", type=int, default=1500); p.add_argument("--seed", type=int, default=20260924)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    manifest = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
    base = load_torch(ROOT / "results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt")
    adapter = load_torch(args.adapter); c = adapter["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(base), rlbench_tasks=c["rlbench_tasks"], rlbench_state_dim=c["rlbench_state_dim"],
        latent_action_dim=c["latent_action_dim"], adapter_rank=c["adapter_rank"],
        spatial_grid_size=c.get("spatial_grid_size", 0), spatial_encoder_kind=c.get("spatial_encoder_kind", "flat"),
        task_action_rank=c.get("task_action_rank", 0),
    ).to(device).eval()
    model.load_adapter_state_dict(adapter["adapter"])
    for parameter in model.parameters(): parameter.requires_grad_(False)
    critic = CandidateCritic(model.hidden, model.horizon, model.latent_action_dim).to(device)
    train = RLBenchEIWAMDataset.from_manifest(manifest, split="train", tasks=(args.task,),
        feature_cache_root=ROOT / "data/rlbench_mt15_feature_cache",
        spatial_cache_root=ROOT / "data/rlbench_mt15_spatial_cache_g16", spatial_grid_size=16)
    val = RLBenchEIWAMDataset.from_manifest(manifest, split="val", tasks=(args.task,),
        feature_cache_root=ROOT / "data/rlbench_mt15_feature_cache",
        spatial_cache_root=ROOT / "data/rlbench_mt15_spatial_cache_g16", spatial_grid_size=16)
    gen = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(train.sampling_weights("task-phase-balanced"), len(train), replacement=True, generator=gen)
    tl = DataLoader(train, batch_size=16, sampler=sampler, num_workers=4, pin_memory=True, persistent_workers=True)
    vl = DataLoader(val, batch_size=24, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    opt = torch.optim.AdamW(critic.parameters(), lr=2e-4, weight_decay=1e-4)
    it = iter(tl); best = float("inf"); history = []
    for step in range(1, args.steps + 1):
        try: raw = next(it)
        except StopIteration: it = iter(tl); raw = next(it)
        batch = move(raw, device)
        with torch.no_grad(): context, latent, world, decoded = candidates(model, batch)
        target_cost, _ = costs(decoded, batch["future_actions"])
        k, b = target_cost.shape
        expanded = context.unsqueeze(0).expand(k, -1, -1).reshape(k * b, -1)
        pred = critic(expanded, world.reshape(k * b, -1), latent.reshape(k * b, *latent.shape[2:])).reshape(k, b)
        regression = F.smooth_l1_loss(pred, target_cost)
        target_prob = torch.softmax(-target_cost.detach() / 0.05, dim=0)
        ranking = -(target_prob * torch.log_softmax(-pred / 0.05, dim=0)).sum(0).mean()
        loss = regression + 0.10 * ranking
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 5.0); opt.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            metrics = evaluate(model, critic, vl, device, 100)
            row = {"step": step, "train_loss": float(loss), **metrics}; history.append(row); print(json.dumps(row), flush=True)
            payload = {"schema": "sparseroute-wam.rlbench-action-critic.v1", "task": args.task,
                "source_split": "train_0_63", "selection_split": "offline_selection_64_71",
                "official_validation_used": False, "sealed_test_used": False,
                "shared_model_adapter": str(args.adapter), "critic_config": {"rank": 128, "candidates": 7},
                "parameter_count": sum(p.numel() for p in critic.parameters()), "state_dict": critic.state_dict(),
                "history": history, "seed": args.seed}
            torch.save(payload, args.out / "critic_latest.pt")
            if metrics["chosen_mae4"] < best:
                best = metrics["chosen_mae4"]; torch.save(payload, args.out / "critic_best.pt")
    summary = {"schema": "sparseroute-wam.rlbench-action-critic-training-summary.v1", "best_selection_mae4": best,
        "parameter_count": sum(p.numel() for p in critic.parameters()), "history": history,
        "official_validation_used": False, "sealed_test_used": False}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
