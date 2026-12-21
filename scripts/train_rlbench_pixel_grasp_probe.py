#!/usr/bin/env python3
"""Train-only tiny pixel affordance probe for first gripper-close pose.

This is an observation-to-waypoint diagnostic, not an online action policy.
Only episodes 0..63 fit weights; 64..71 select a checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset


class PixelGraspProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.token = nn.Linear(98, 96)
        self.query = nn.Parameter(torch.zeros(96))
        self.state = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 32), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(130, 128), nn.SiLU(),
                                    nn.Linear(128, 3))

    def forward(self, images, state):
        features = self.stem(images)
        batch, channels, height, width = features.shape
        y = torch.linspace(-1, 1, height, device=features.device)
        x = torch.linspace(-1, 1, width, device=features.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
        tokens = features.permute(0, 2, 3, 1).reshape(batch, -1, channels)
        projected = self.token(torch.cat(
            (tokens, coordinates.expand(batch, -1, -1)), dim=-1))
        attention = torch.softmax(
            (projected * self.query).sum(dim=-1) / 96 ** 0.5, dim=-1)
        pooled = (attention.unsqueeze(-1) * projected).sum(dim=1)
        xy = (attention.unsqueeze(-1) * coordinates).sum(dim=1)
        return self.output(torch.cat((pooled, xy, self.state(state)), dim=-1))


def examples(data):
    closure = {}
    for position, episode in enumerate(data.episodes):
        if episode.episode_index >= 1000:
            continue
        actions = np.load(episode.path / "actions.npy", mmap_mode="r")
        found = np.flatnonzero(actions[:, 6] < 0.5)
        if len(found):
            pose = np.load(episode.path / "ee_pose.npy", mmap_mode="r")
            closure[position] = (int(found[0]),
                                 np.asarray(pose[int(found[0]), :3], np.float32))
    images, states, targets, phases = [], [], [], []
    selected = [
        (index, window)
        for index, window in enumerate(data.windows)
        if window.episode_index in closure
        and window.timestep <= closure[window.episode_index][0]
    ]
    for index, window in selected:
        close_step, target = closure[window.episode_index]
        row = data[index]
        images.append(row["context_highres_spatial"][-1].reshape(6, 64, 64))
        states.append(row["robot_state"][-1])
        targets.append(target)
        phases.append("initial" if window.timestep <= 4 else
                      "late" if close_step - window.timestep <= 16 else "middle")
    if not images:
        raise ValueError("no pre-grasp windows found in selected split")
    return (torch.stack(images), torch.stack(states),
            torch.from_numpy(np.stack(targets)), np.asarray(phases))


def evaluate(model, data, mean, std):
    images, states, targets, phases = data
    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 64):
            predicted = model(images[start:start + 64].cuda(),
                              states[start:start + 64].cuda()).cpu()
            predictions.append(predicted * std + mean)
    errors = (torch.cat(predictions) - targets).norm(dim=-1).numpy() * 1000
    result = {"all_mean_mm": float(errors.mean()),
              "all_p90_mm": float(np.quantile(errors, 0.9))}
    for phase in ("initial", "middle", "late"):
        selected = phases == phase
        result[phase + "_count"] = int(selected.sum())
        result[phase + "_mean_mm"] = float(errors[selected].mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(20260913)
    torch.set_num_threads(4)
    kwargs = dict(feature_cache_root=args.feature_cache_root,
                  spatial_cache_root=args.spatial_cache_root,
                  spatial_grid_size=16,
                  highres_spatial_cache_root=args.highres_spatial_cache_root,
                  highres_query_grid_size=64)
    train_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["pick_and_lift"], **kwargs)
    selection_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=["pick_and_lift"], **kwargs)
    train = examples(train_data)
    selection = examples(selection_data)
    mean = train[2].mean(dim=0)
    std = train[2].std(dim=0).clamp_min(0.01)
    model = PixelGraspProbe().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005,
                                  weight_decay=0.0001)
    phase_groups = [
        torch.as_tensor(np.flatnonzero(train[3] == phase), device="cuda")
        for phase in ("initial", "middle", "late")
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for step in range(1, args.steps + 1):
        indices = torch.cat([
            group[torch.randint(len(group), (count,), device="cuda")]
            for group, count in zip(phase_groups, (44, 42, 42))
        ])
        predicted = model(train[0][indices].cuda(), train[1][indices].cuda())
        target = ((train[2][indices] - mean) / std).cuda()
        loss = (predicted - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            report = {"step": step, "train_loss": float(loss.detach()),
                      "train": evaluate(model, train, mean, std),
                      "selection": evaluate(model, selection, mean, std)}
            history.append(report)
            print(json.dumps(report), flush=True)
            metric = report["selection"]["initial_mean_mm"]
            if metric < best:
                best = metric
                torch.save({"schema": "eiwam.rlbench.pixel-grasp-probe.v1",
                            "source_split": "train_0_to_63",
                            "selection_split": "offline_64_to_71",
                            "action_policy": False,
                            "grid_size": 64,
                            "model": {key: value.detach().cpu()
                                      for key, value in model.state_dict().items()},
                            "mean": mean, "std": std},
                           args.output_dir / "pixel_grasp_probe_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "eiwam.rlbench.pixel-grasp-probe-summary.v1",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_windows": len(train[0]),
        "selection_windows": len(selection[0]),
        "best_selection_initial_mm": best,
        "test_used": False,
        "history": history,
    }, indent=2))


if __name__ == "__main__":
    main()
