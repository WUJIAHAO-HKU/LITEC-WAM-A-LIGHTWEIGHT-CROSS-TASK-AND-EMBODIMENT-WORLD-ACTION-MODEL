#!/usr/bin/env python3
"""Audit a learned action mixer at train-source on-policy handoff states only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch
from train_rlbench_waypoint_action_mixer import get_features, metrics, prepared


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--mixer-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = load_torch(args.adapter)
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    payload = load_torch(args.mixer_checkpoint)
    if payload.get("schema") != "sparseroute-wam.rlbench-waypoint-action-mixer.v1":
        raise ValueError("invalid mixer checkpoint")
    probe_state = payload["waypoint_probe"]["state_dict"]
    probe_width = int(probe_state["1.weight"].shape[0])
    probe = nn.Sequential(nn.LayerNorm(model.hidden),
                          nn.Linear(model.hidden, probe_width), nn.SiLU(),
                          nn.Linear(probe_width, 3)).cuda().eval()
    probe.load_state_dict(probe_state, strict=True)
    mixer_state = payload["state_dict"]
    mixer_width = int(mixer_state["1.weight"].shape[0])
    mixer = nn.Sequential(nn.LayerNorm(model.hidden + 6),
                          nn.Linear(model.hidden + 6, mixer_width), nn.SiLU(),
                          nn.Linear(mixer_width, 1)).cuda().eval()
    mixer.load_state_dict(mixer_state, strict=True)
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["pick_and_lift"],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=int(checkpoint["ei_config"].get("highres_query_grid_size", 0)))
    result = {}
    for prefix in (20, 160, 240):
        indices = [index for index, window in enumerate(data.windows)
                   if data.episodes[window.episode_index].min_training_timestep == prefix
                   and window.timestep == prefix]
        features = prepared(get_features(data, indices, model, probe, 8),
                            torch.device("cuda"))
        row = metrics(mixer, features)["pick_and_lift"]
        base = features["base"].cpu().numpy()
        waypoint = features["waypoint"].cpu().numpy()
        target = features["target"].cpu().numpy()
        difference = waypoint - base
        denominator = (difference * difference).sum(-1).clip(min=1e-12)
        ideal_alpha = np.clip(((target - base) * difference).sum(-1) / denominator,
                              0.0, 1.0)
        row["ideal_alpha_mean_for_first_step_only"] = round(float(ideal_alpha.mean()), 4)
        row["fixed_half_xyz_mean_mm"] = round(float(np.linalg.norm(
            base + 0.5 * difference - target, axis=-1).mean() * 1000), 4)
        row["waypoint_only_xyz_mean_mm"] = round(float(np.linalg.norm(
            waypoint - target, axis=-1).mean() * 1000), 4)
        row["oracle_blend_xyz_mean_mm_diagnostic_only"] = round(float(np.linalg.norm(
            base + ideal_alpha[:, None] * difference - target, axis=-1).mean() * 1000), 4)
        result[prefix] = row
    print(json.dumps({"schema": "sparseroute-wam.rlbench-mixer-handoff-audit.v1",
                      "train_source_only": True, "handoff": result}, indent=2))


if __name__ == "__main__":
    main()
