#!/usr/bin/env python3
"""Train-only spatial contact-localization probe, not an action controller.

Supervision is each original expert demo's first gripper-close EE pose projected
into its front image. Original episodes 0..63 train, 64..71 select, others unused.
No color threshold, object mask, trajectory replay or test labels are consumed.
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


class ContactHeatmap(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1), nn.SiLU(),
            nn.Conv2d(96, 1, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image).flatten(1)


def project(world_xyz: np.ndarray, intrinsic: np.ndarray,
            camera_to_world: np.ndarray) -> np.ndarray:
    camera = np.linalg.solve(camera_to_world, np.r_[world_xyz, 1.0])[:3]
    homogeneous = intrinsic @ camera
    return (homogeneous[:2] / homogeneous[2]).astype(np.float32)


def unproject_at_height(pixel: np.ndarray, height: float,
                        intrinsic: np.ndarray,
                        camera_to_world: np.ndarray) -> np.ndarray:
    ray_cam = np.linalg.solve(intrinsic, np.r_[pixel, 1.0])
    ray_world = camera_to_world[:3, :3] @ ray_cam
    camera_origin = camera_to_world[:3, 3]
    distance = (height - camera_origin[2]) / ray_world[2]
    return (camera_origin + distance * ray_world).astype(np.float32)


def load_split(root: Path, indices: range, intrinsic: np.ndarray,
               camera_to_world: np.ndarray, max_frame: int = 20):
    images, pixels, poses, origins = [], [], [], []
    for index in indices:
        episode = root / f"pick_and_lift__variation0__episode{index}"
        actions = np.load(episode / "actions.npy", mmap_mode="r")
        close = np.flatnonzero(actions[:, 6] < 0.5)
        if not len(close):
            raise ValueError(f"episode {index} lacks gripper close")
        first_close = int(close[0])
        pose = np.asarray(np.load(episode / "ee_pose.npy", mmap_mode="r")
                          [first_close, :3], np.float32)
        uv = project(pose, intrinsic, camera_to_world)
        if not np.all((uv >= -4) & (uv < 132)):
            raise ValueError(f"episode {index} projected beyond image margin: {uv}")
        uv = np.clip(uv, 0.0, 127.5)
        for frame in range(0, min(first_close, max_frame) + 1, 4):
            rgb = np.asarray(Image.open(episode / "head_images" /
                                        f"{frame:06d}.png").convert("RGB"))
            if rgb.shape != (128, 128, 3):
                raise ValueError(f"unexpected image shape {rgb.shape}")
            images.append(np.transpose(rgb, (2, 0, 1)).copy())
            pixels.append(uv)
            poses.append(pose)
            origins.append(index)
    return (torch.from_numpy(np.stack(images)).float().div_(255),
            torch.from_numpy(np.stack(pixels)),
            torch.from_numpy(np.stack(poses)), np.asarray(origins))


def expected_pixel(logits: torch.Tensor) -> torch.Tensor:
    side = int(logits.shape[1] ** 0.5)
    coords = (torch.arange(side, device=logits.device).float() + 0.5) * (128 / side)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    lattice = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
    probabilities = logits.softmax(dim=-1)
    return (probabilities.unsqueeze(-1) * lattice).sum(dim=1)


def train_loss(logits: torch.Tensor, pixel: torch.Tensor) -> torch.Tensor:
    side = int(logits.shape[1] ** 0.5)
    coords = (torch.arange(side, device=logits.device).float() + 0.5) * (128 / side)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    lattice = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
    squared = ((lattice - pixel[:, None, :]) / 4).square().sum(dim=-1)
    target = torch.softmax(-squared / (2 * 1.4 ** 2), dim=-1)
    classification = -(target * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    localization = F.smooth_l1_loss(expected_pixel(logits), pixel, beta=8)
    return classification + 0.05 * localization


def augment(image: torch.Tensor, pixel: torch.Tensor):
    batch = len(image)
    shift = torch.randint(-9, 10, (batch, 2), device=image.device).float()
    theta = torch.eye(2, 3, device=image.device)[None].repeat(batch, 1, 1)
    theta[:, 0, 2] = -2 * shift[:, 0] / 128
    theta[:, 1, 2] = -2 * shift[:, 1] / 128
    grid = F.affine_grid(theta, image.size(), align_corners=False)
    image = F.grid_sample(image, grid, align_corners=False)
    image = (image * torch.empty(batch, 1, 1, 1, device=image.device)
             .uniform_(0.8, 1.2) +
             torch.empty(batch, 1, 1, 1, device=image.device)
             .uniform_(-0.05, 0.05)).clamp(0, 1)
    return image, pixel + shift


def evaluate(model, split, intrinsic, camera_to_world, mean_z):
    images, pixels, poses, origins = split
    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), 64):
            predictions.append(expected_pixel(model(images[start:start + 64].cuda())).cpu())
    prediction = torch.cat(predictions).numpy()
    pixel_errors = np.linalg.norm(prediction - pixels.numpy(), axis=1)
    xyz_prediction = np.stack([
        unproject_at_height(uv, mean_z, intrinsic, camera_to_world)
        for uv in prediction])
    world_errors = np.linalg.norm(xyz_prediction - poses.numpy(), axis=1) * 1000
    first_frame = np.arange(len(origins)) % 6 == 0
    return {"mean_pixel_error": float(pixel_errors.mean()),
            "p90_pixel_error": float(np.quantile(pixel_errors, 0.9)),
            "mean_world_error_mm": float(world_errors.mean()),
            "first_frame_mean_pixel_error": float(pixel_errors[first_frame].mean()),
            "first_frame_mean_world_error_mm": float(world_errors[first_frame].mean()),
            "episodes": int(len(np.unique(origins))), "frames": len(origins)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    torch.manual_seed(20260913)
    np.random.seed(20260913)
    torch.set_num_threads(4)
    calibration = json.loads(args.calibration.read_text())
    intrinsic = np.asarray(calibration["front_camera_intrinsics"], np.float64)
    camera_to_world = np.asarray(calibration["front_camera_extrinsics"], np.float64)
    train = load_split(args.converted_root, range(64), intrinsic, camera_to_world)
    selection = load_split(args.converted_root, range(64, 72), intrinsic,
                           camera_to_world)
    mean_z = float(train[2][:, 2].mean())
    model = ContactHeatmap().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.001)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train[0]), (64,))
        images, pixels = augment(train[0][indices].cuda(), train[1][indices].cuda())
        loss = train_loss(model(images), pixels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            train_report = evaluate(model, train, intrinsic, camera_to_world, mean_z)
            selection_report = evaluate(model, selection, intrinsic, camera_to_world,
                                        mean_z)
            row = {"step": step, "loss": float(loss.detach()),
                   "train": train_report, "selection": selection_report}
            print(json.dumps(row), flush=True)
            history.append(row)
            score = selection_report["first_frame_mean_world_error_mm"]
            if score < best:
                best = score
                torch.save({"schema": "eiwam.rlbench.contact-heatmap-probe.v1",
                            "action_policy": False, "source_split": "train_0_to_63",
                            "selection_split": "offline_64_to_71",
                            "test_used": False, "intrinsic": intrinsic,
                            "camera_to_world": camera_to_world, "mean_z": mean_z,
                            "state_dict": {key: value.detach().cpu()
                                           for key, value in model.state_dict().items()}},
                           args.output_dir / "heatmap_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "eiwam.rlbench.contact-heatmap-probe-summary.v1",
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "train_episodes": 64, "selection_episodes": 8,
        "best_selection_first_frame_world_mm": best, "test_used": False,
        "history": history}, indent=2))


if __name__ == "__main__":
    main()
