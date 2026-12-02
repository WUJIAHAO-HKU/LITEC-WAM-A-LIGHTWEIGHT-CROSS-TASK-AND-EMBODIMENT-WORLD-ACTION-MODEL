#!/usr/bin/env python3
"""Compare frozen waypoint probes on identical unseen RLBench handoff frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch
from train_rlbench_local_waypoint_probe import chosen_indices, encode, evaluate, handoff_indices


def load_probe(path: Path) -> nn.Module:
    checkpoint = load_torch(path)
    state = checkpoint["state_dict"]
    width = state["1.weight"].shape[1]
    probe = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                          nn.SiLU(), nn.Linear(128, 3)).cuda().eval()
    probe.load_state_dict(state)
    return probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--early-manifest", type=Path, required=True)
    parser.add_argument("--late-manifest", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--probe", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--handoff-window-steps", type=int, default=12)
    args = parser.parse_args()
    if len(args.probe) < 2:
        raise ValueError("at least two probes are needed for comparison")
    torch.set_num_threads(2)
    checkpoint = load_torch(args.adapter)
    body = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    grid = int(checkpoint["ei_config"].get("highres_query_grid_size", 0))
    dataset_args = dict(feature_cache_root=args.feature_cache_root,
                        spatial_cache_root=args.spatial_cache_root,
                        spatial_grid_size=16,
                        highres_spatial_cache_root=args.highres_spatial_cache_root,
                        highres_query_grid_size=grid)
    early = RLBenchEIWAMDataset.from_manifest(args.early_manifest, split="train",
                                             tasks=["pick_and_lift"], **dataset_args)
    late = RLBenchEIWAMDataset.from_manifest(args.late_manifest, split="train",
                                            tasks=["pick_and_lift"], **dataset_args)
    selection = RLBenchEIWAMDataset.from_manifest(args.selection_manifest, split="val",
                                                 tasks=["pick_and_lift"], **dataset_args)
    indices = {
        "early_handoff": (early, handoff_indices(
            early, origins={12, 13, 14, 15}, horizon=args.horizon,
            handoff_window_steps=args.handoff_window_steps)),
        "late_handoff": (late, handoff_indices(
            late, origins={4, 5, 6, 7}, horizon=args.horizon,
            handoff_window_steps=args.handoff_window_steps)),
        "selection": (selection, chosen_indices(
            selection, source="original", per_task=128, horizon=args.horizon,
            heldout_pick_origins=set(), handoff_window_steps=args.handoff_window_steps)),
    }
    encoded = {name: encode(data, windows, body, args.horizon, 32)
               for name, (data, windows) in indices.items()}
    del body
    torch.cuda.empty_cache()
    result = {str(path): {name: evaluate(load_probe(path), value)["pick_and_lift"]
                          for name, value in encoded.items()}
              for path in args.probe}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
