#!/usr/bin/env python3
"""Train-only wrist-RGB contact-readiness event probe for RLBench Pick.

The network learns from original expert episodes 0..63; 64..71 are used only
for selection. Labels mark the last two observations before the first expert
gripper-close as ready, with earlier observations as negatives. No simulator
object IDs, test labels, hand-coded color masks or trajectory replay are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from train_eiwam_arx5 import load_torch
from train_rlbench_contact_heatmap_probe import (
    ContactHeatmap, unproject_at_height,
)


class WristContactGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(135), nn.Linear(135, 64),
                                  nn.SiLU(), nn.Linear(64, 1))

    def forward(self, wrist: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        feature = self.encoder(wrist)
        pooled = torch.cat((feature.mean((2, 3)),
                            feature.amax((2, 3)), geometry), dim=-1)
        return self.head(pooled).flatten()


def local_peak_pixel(logits: torch.Tensor) -> torch.Tensor:
    side = int(logits.shape[-1] ** 0.5)
    probability = logits.softmax(-1).reshape(-1, side, side)
    yy, xx = torch.meshgrid(torch.arange(side, device=logits.device),
                            torch.arange(side, device=logits.device), indexing="ij")
    lattice = torch.stack(((xx.float() + 0.5) * (128 / side),
                           (yy.float() + 0.5) * (128 / side)), dim=-1)
    result = []
    for distribution in probability:
        peak = int(distribution.argmax())
        row, column = divmod(peak, side)
        mask = ((yy - row).abs() <= 2) & ((xx - column).abs() <= 2)
        local = distribution * mask
        result.append((local[..., None] * lattice).sum((0, 1)) / local.sum())
    return torch.stack(result)


def load_split(root: Path, indices: range, heatmap: nn.Module,
               payload: dict) -> dict:
    wrists, geometry, labels, phases, origins = [], [], [], [], []
    for index in indices:
        episode = root / f"pick_and_lift__variation0__episode{index}"
        front = np.asarray(Image.open(episode / "head_images" /
                                      "000000.png").convert("RGB"), np.uint8)
        if front.shape != (128, 128, 3):
            raise ValueError(f"original front camera is not 128px: {episode}")
        front_tensor = torch.from_numpy(front.transpose(2, 0, 1).copy()).float()
        with torch.no_grad():
            pixel = local_peak_pixel(heatmap(front_tensor[None].cuda() / 255))[0]
        goal = unproject_at_height(pixel.cpu().numpy(), float(payload["mean_z"]),
                                   payload["intrinsic"], payload["camera_to_world"])
        actions = np.load(episode / "actions.npy", mmap_mode="r")
        poses = np.load(episode / "ee_pose.npy", mmap_mode="r")
        found = np.flatnonzero(actions[:, 6] < 0.5)
        if not len(found):
            raise ValueError(f"episode {index} lacks first gripper close")
        close = int(found[0])
        early = list(range(0, max(0, close - 13), 8))
        near = list(range(max(0, close - 12), max(0, close - 3), 2))
        positive = list(range(max(0, close - 2), close + 1))
        selected = [(frame, 0.0, "early") for frame in early]
        selected += [(frame, 0.0, "near") for frame in near]
        selected += [(frame, 1.0, "ready") for frame in positive]
        for frame, label, phase in selected:
            rgb = np.asarray(Image.open(episode / "left_wrist_images" /
                                        f"{frame:06d}.png").convert("RGB"), np.uint8)
            if rgb.shape != (128, 128, 3):
                raise ValueError(f"original wrist camera is not 128px: {episode}")
            wrists.append(rgb.transpose(2, 0, 1).copy())
            pose = np.asarray(poses[frame], np.float32)
            geometry.append(np.r_[(goal - pose[:3]) / 0.25, pose[3:7]])
            labels.append(label)
            phases.append(phase)
            origins.append(index)
    return {"wrist": torch.from_numpy(np.stack(wrists)),
            "geometry": torch.from_numpy(np.stack(geometry)).float(),
            "label": torch.as_tensor(labels, dtype=torch.float32),
            "phase": np.asarray(phases), "origin": np.asarray(origins)}


def augment(wrist: torch.Tensor) -> torch.Tensor:
    batch = len(wrist)
    brightness = torch.empty(batch, 1, 1, 1, device=wrist.device).uniform_(0.82, 1.18)
    bias = torch.empty(batch, 1, 1, 1, device=wrist.device).uniform_(-0.04, 0.04)
    return (wrist * brightness + bias).clamp(0, 1)


def evaluate(model: nn.Module, split: dict) -> dict:
    predictions = []
    with torch.no_grad():
        for start in range(0, len(split["label"]), 64):
            wrist = split["wrist"][start:start + 64].cuda().float() / 255
            geometry = split["geometry"][start:start + 64].cuda()
            predictions.append(model(wrist, geometry).sigmoid().cpu().numpy())
    probability = np.concatenate(predictions)
    phase = split["phase"]
    selected = probability >= 0.5
    report = {"count": len(probability),
              "bce": float(F.binary_cross_entropy(
                  torch.from_numpy(probability).clamp(1e-6, 1 - 1e-6),
                  split["label"]).item())}
    for name, mask in (("ready_tpr", phase == "ready"),
                       ("near_false_close_rate", phase == "near"),
                       ("early_false_close_rate", phase == "early")):
        report[name] = float(selected[mask].mean()) if mask.any() else None
        report[name + "_count"] = int(mask.sum())
        report[name + "_probability_mean"] = float(probability[mask].mean()) if mask.any() else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--heatmap-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(20260914)
    torch.set_num_threads(4)
    heatmap_payload = load_torch(args.heatmap_checkpoint)
    if (heatmap_payload.get("schema") != "eiwam.rlbench.contact-heatmap-probe.v1"
            or heatmap_payload.get("source_split") != "train_0_to_63"
            or heatmap_payload.get("test_used") is not False):
        raise ValueError("contact heatmap must be fitted on original train episodes")
    heatmap = ContactHeatmap().cuda().eval()
    heatmap.load_state_dict(heatmap_payload["state_dict"])
    for parameter in heatmap.parameters():
        parameter.requires_grad_(False)
    train = load_split(args.converted_root, range(64), heatmap, heatmap_payload)
    selection = load_split(args.converted_root, range(64, 72), heatmap,
                           heatmap_payload)
    del heatmap
    torch.cuda.empty_cache()
    model = WristContactGate().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003,
                                  weight_decay=0.001)
    positives = torch.nonzero(train["label"] > 0.5).flatten()
    negatives = torch.nonzero(train["label"] < 0.5).flatten()
    if not len(positives) or not len(negatives):
        raise ValueError("contact labels must include both ready and not ready")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    for step in range(1, args.steps + 1):
        indices = torch.cat((positives[torch.randint(len(positives), (64,))],
                             negatives[torch.randint(len(negatives), (64,))]))
        wrist = augment(train["wrist"][indices].cuda().float() / 255)
        geometry = train["geometry"][indices].cuda()
        geometry[:, :3] += torch.randn_like(geometry[:, :3]) * 0.03
        labels = train["label"][indices].cuda()
        logits = model(wrist, geometry)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            train_report = evaluate(model, train)
            selection_report = evaluate(model, selection)
            score = (100 * selection_report["near_false_close_rate"] +
                     30 * selection_report["early_false_close_rate"] +
                     10 * (1 - selection_report["ready_tpr"]) +
                     selection_report["bce"])
            row = {"step": step, "loss": float(loss.detach()),
                   "train": train_report, "selection": selection_report,
                   "selection_score": score}
            print(json.dumps(row), flush=True)
            history.append(row)
            if score < best:
                best = score
                torch.save({"schema": "eiwam.rlbench.wrist-contact-gate.v1",
                            "source_split": "train_0_to_63",
                            "selection_split": "offline_64_to_71",
                            "test_used": False,
                            "heatmap_checkpoint": str(args.heatmap_checkpoint),
                            "state_dict": {key: value.detach().cpu()
                                           for key, value in model.state_dict().items()}},
                           args.output_dir / "wrist_contact_gate_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "eiwam.rlbench.wrist-contact-gate-summary.v1",
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "train_frames": len(train["label"]),
        "selection_frames": len(selection["label"]),
        "train_ready_frames": len(positives),
        "best_score": best, "test_used": False,
        "history": history}, indent=2))


if __name__ == "__main__":
    main()
