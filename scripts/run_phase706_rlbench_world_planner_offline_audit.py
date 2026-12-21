#!/usr/bin/env python3
"""Offline audit: can EI-WAM world predictions rank sampled RLBench actions?"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sparseroute_wam.data import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(20260923)
    np.random.seed(20260923)
    device = torch.device("cuda")
    manifest_path = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
    manifest = json.loads(manifest_path.read_text())
    checkpoint = load_torch(ROOT / "results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt")
    adapter = load_torch(args.adapter)
    config = adapter["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(checkpoint),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config.get("task_action_rank", 0)),
    ).to(device).eval()
    model.load_adapter_state_dict(adapter["adapter"])
    data = RLBenchEIWAMDataset.from_manifest(
        manifest_path,
        split="val",
        feature_cache_root=ROOT / "data/rlbench_mt15_feature_cache",
        spatial_cache_root=ROOT / "data/rlbench_mt15_spatial_cache_g16",
        spatial_grid_size=16,
    )
    loader = DataLoader(data, batch_size=24, shuffle=False, num_workers=4, pin_memory=True)
    penalties = (0.0, 0.02, 0.05, 0.10, 0.20)
    totals = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    phase_axis = torch.arange(5, device=device, dtype=torch.float32)
    with torch.no_grad():
        for batch_index, raw in enumerate(loader):
            if batch_index >= args.max_batches:
                break
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in raw.items()
            }
            context = model.encode_rlbench_context(batch)
            task_index = batch["task_index"]
            anchor = model._anchor_latent(context, task_index)
            candidates = [anchor]
            for blend in (0.85, 0.70, 0.50):
                for _ in range(4):
                    sampled = model.rlbench_action_flow.sample(context, steps=12)
                    candidates.append(anchor * blend + sampled * (1.0 - blend))
            latent = torch.stack(candidates, dim=0)
            k, b, h, d = latent.shape
            expanded_context = context.unsqueeze(0).expand(k, -1, -1).reshape(k * b, -1)
            world = model.predict_rlbench_world(expanded_context, latent.reshape(k * b, h, d))
            phase_prob = world["phase_logits"].softmax(-1).reshape(k, b, h, 5)
            progress = (phase_prob[..., -4:, :] * phase_axis).sum(-1).mean(-1)
            deviation = (latent - anchor.unsqueeze(0)).abs().mean(dim=(2, 3))
            decoded = model.rlbench_action_codec.decode(latent.reshape(k * b, h, d)).reshape(k, b, h, -1)
            target = batch["future_actions"]
            first_mae = (decoded[:, :, 0, :6] - target[None, :, 0, :6]).abs().mean(-1)
            anchor_mae = first_mae[0]
            oracle_mae = first_mae.min(0).values
            task_names = [str(x) for x in raw["task"]]
            for j, task in enumerate(task_names):
                counts[task] += 1
                totals[task]["anchor"] += float(anchor_mae[j])
                totals[task]["oracle"] += float(oracle_mae[j])
                for penalty in penalties:
                    score = progress[:, j] - penalty * deviation[:, j]
                    choice = int(score.argmax())
                    totals[task][f"world_{penalty:.2f}"] += float(first_mae[choice, j])
                    totals[task][f"improved_{penalty:.2f}"] += float(first_mae[choice, j] < anchor_mae[j])
    report = {
        "schema": "sparseroute-wam.rlbench-phase706-world-planner-offline-audit.v1",
        "source_split": "offline_selection_64_71",
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": 13,
        "tasks": {},
    }
    for task in sorted(counts):
        n = counts[task]
        report["tasks"][task] = {"samples": n}
        for key, value in totals[task].items():
            report["tasks"][task][key] = value / n
    report["macro"] = {
        key: float(np.mean([row[key] for row in report["tasks"].values()]))
        for key in next(iter(report["tasks"].values())) if key != "samples"
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
