#!/usr/bin/env python3
"""Learn a tiny contact-goal-conditioned action adapter over frozen EI-WAM.

Both the goal heatmap and EI-WAM body are frozen. Expert actions from original
train episodes 0..63 supervise this head; original 64..71 only select a model.
No trajectory replay, color heuristic, test label or simulator ground truth is
used at inference. This script writes a candidate, never promotes it online.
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
from scipy.spatial.transform import Rotation

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset, RLBenchWindow
from train_eiwam_arx5 import build_backbone, load_torch
from train_rlbench_contact_heatmap_probe import (
    ContactHeatmap, expected_pixel, unproject_at_height,
)
from train_rlbench_wrist_contact_gate import local_peak_pixel


class ContactGoalAdapter(nn.Module):
    def __init__(self, action_mode: str = "residual",
                 gripper_mode: str = "additive",
                 learn_rotation: bool = False) -> None:
        super().__init__()
        if action_mode not in {"residual", "waypoint"}:
            raise ValueError(f"unsupported contact goal action mode: {action_mode}")
        if gripper_mode not in {"additive", "standalone"}:
            raise ValueError(f"unsupported contact goal gripper mode: {gripper_mode}")
        self.action_mode = action_mode
        self.gripper_mode = gripper_mode
        self.learn_rotation = learn_rotation
        self.net = nn.Sequential(nn.LayerNorm(15), nn.Linear(15, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(),
                                 nn.Linear(64, 7 if learn_rotation else 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features: torch.Tensor, base: torch.Tensor):
        output = self.net(features)
        xyz = (base[:, :3] + 0.04 * torch.tanh(output[:, :3])
               if self.action_mode == "residual" else
               0.025 * torch.tanh(output[:, :3]))
        grip_index = 6 if self.learn_rotation else 3
        gripper_logit = (base[:, 6] + 8.0 * torch.tanh(output[:, grip_index])
                         if self.gripper_mode == "additive" else
                         8.0 * torch.tanh(output[:, grip_index]))
        if self.learn_rotation:
            rotation = (base[:, 3:6] + 0.12 * torch.tanh(output[:, 3:6])
                        if self.action_mode == "residual" else
                        0.12 * torch.tanh(output[:, 3:6]))
            return xyz, gripper_logit, rotation
        return xyz, gripper_logit


def relative_rotvec(current_xyzw: np.ndarray,
                    target_xyzw: np.ndarray) -> np.ndarray:
    """RLBench contract: target * inverse(current), shortest rotvec."""
    return (Rotation.from_quat(target_xyzw)
            * Rotation.from_quat(current_xyzw).inv()).as_rotvec().astype(np.float32)


def adapter_features(goal_xyz: torch.Tensor, state: torch.Tensor,
                     base: torch.Tensor) -> torch.Tensor:
    return torch.cat(((goal_xyz - state[:, :3]) / 0.25, state[:, 3:7],
                      state[:, 7:8], base[:, :3] / 0.02,
                      base[:, 3:6] / 0.2, base[:, 6:7] / 4.0), dim=-1)


def initial_goals(data: RLBenchEIWAMDataset, heatmap: nn.Module,
                  checkpoint: dict, decoder: str = "global_mean") -> dict[int, np.ndarray]:
    images, positions = [], []
    original_paths = {episode.episode_index: episode.path
                      for episode in data.episodes if episode.episode_index < 1000}
    for position, episode in enumerate(data.episodes):
        index = episode.episode_index
        if index >= 3000:
            origin = (index - 3000) // 16
            if not 0 <= origin <= 63 or episode.min_training_timestep <= 0:
                raise ValueError("recovery episode is not from train origins 0..63")
            source_path = original_paths[origin]
        elif not 0 <= index <= 71:
            raise ValueError("only original train/selection episodes 0..71 are allowed")
        else:
            source_path = episode.path
        rgb = np.asarray(Image.open(source_path / "head_images" / "000000.png")
                         .convert("RGB"), dtype=np.uint8)
        if rgb.shape != (128, 128, 3):
            raise ValueError(f"unexpected front image shape {rgb.shape}")
        images.append(torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 255)
        positions.append(position)
    pixels = []
    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch = torch.stack(images[start:start + 32]).cuda()
            logits = heatmap(batch)
            pixels.extend((local_peak_pixel(logits) if decoder == "local_peak"
                           else expected_pixel(logits)).cpu().numpy())
    return {
        position: unproject_at_height(pixel, float(checkpoint["mean_z"]),
                                      checkpoint["intrinsic"],
                                      checkpoint["camera_to_world"])
        for position, pixel in zip(positions, pixels)
    }


def make_features(data: RLBenchEIWAMDataset, model: nn.Module,
                  goals: dict[int, np.ndarray], batch_size: int,
                  waypoint_horizon: int = 16,
                  include_close_windows: bool = False) -> dict:
    close_steps = {}
    poses = {}
    for position, episode in enumerate(data.episodes):
        actions = np.load(episode.path / "actions.npy", mmap_mode="r")
        found = np.flatnonzero(actions[:, 6] < 0.5)
        if len(found):
            close_steps[position] = int(found[0])
            poses[position] = np.load(episode.path / "ee_pose.npy", mmap_mode="r")
    if include_close_windows:
        existing = {(window.episode_index, window.timestep)
                    for window in data.windows}
        for position, close in close_steps.items():
            episode = data.episodes[position]
            last_allowed = episode.frames - data.horizon * data.frame_interval
            for timestep in range(max(episode.min_training_timestep,
                                      close - 5), close + 1):
                if timestep <= last_allowed and (position, timestep) not in existing:
                    data.windows.append(RLBenchWindow(position, timestep))
                    existing.add((position, timestep))
    chosen = [(index, window) for index, window in enumerate(data.windows)
              if window.episode_index in close_steps
              and window.timestep <= close_steps[window.episode_index]]
    if not chosen:
        raise ValueError("no original pre-grasp windows")
    outputs = {name: [] for name in ("feature", "base", "target", "goal", "state",
                                     "waypoint_step", "waypoint_rotation_step")}
    state_mean = np.asarray(data.normalizer.state_mean, np.float32)
    state_std = np.asarray(data.normalizer.state_std, np.float32)
    keys = ("context_visual", "context_spatial", "context_highres_spatial",
            "robot_state", "task_index")
    with torch.no_grad():
        for start in range(0, len(chosen), batch_size):
            part = chosen[start:start + batch_size]
            rows = [data[index] for index, _ in part]
            batch = {key: torch.stack([row[key] for row in rows]).cuda()
                     for key in keys if key in rows[0]}
            base_normalized = model.sample_rlbench_actions(
                batch, steps=12, anchor_weight=1.0)[:, 0].float().cpu().numpy()
            base = data.normalizer.denormalize_actions(base_normalized)
            target_normalized = torch.stack([row["future_actions"][0]
                                             for row in rows]).numpy()
            target = data.normalizer.denormalize_actions(target_normalized)
            state_normalized = torch.stack([row["robot_state"][-1]
                                            for row in rows]).numpy()
            state = state_normalized * state_std + state_mean
            goal = np.stack([goals[window.episode_index]
                             for _, window in part]).astype(np.float32)
            waypoint_step = np.stack([
                (np.asarray(poses[window.episode_index][min(
                    window.timestep + waypoint_horizon,
                    close_steps[window.episode_index]), :3], np.float32)
                 - state[row_index, :3]) / waypoint_horizon
                for row_index, (_, window) in enumerate(part)
            ]).astype(np.float32)
            waypoint_rotation_step = np.stack([
                relative_rotvec(
                    state[row_index, 3:7],
                    np.asarray(poses[window.episode_index][min(
                        window.timestep + waypoint_horizon,
                        close_steps[window.episode_index]), 3:7], np.float32)
                ) / waypoint_horizon
                for row_index, (_, window) in enumerate(part)
            ]).astype(np.float32)
            features = adapter_features(torch.from_numpy(goal),
                                        torch.from_numpy(state),
                                        torch.from_numpy(base))
            for name, value in (("feature", features), ("base", torch.from_numpy(base)),
                                ("target", torch.from_numpy(target)),
                                ("goal", torch.from_numpy(goal)),
                                ("state", torch.from_numpy(state)),
                                ("waypoint_step", torch.from_numpy(waypoint_step)),
                                ("waypoint_rotation_step",
                                 torch.from_numpy(waypoint_rotation_step))):
                outputs[name].append(value)
    return {name: torch.cat(parts).float() for name, parts in outputs.items()}


def evaluate(adapter: nn.Module, data: dict) -> dict:
    with torch.no_grad():
        output = adapter(data["feature"].cuda(), data["base"].cuda())
        xyz, grip = output[:2]
        rotation = output[2] if adapter.learn_rotation else None
        target = data["target"].cuda()
        error = (xyz - target[:, :3]).norm(dim=-1).cpu().numpy() * 1000
        base_error = (data["base"][:, :3] - data["target"][:, :3]).norm(
            dim=-1).numpy() * 1000
        target_open = target[:, 6] >= 0.5
        predicted_open = grip >= 0.0
        closed = ~target_open
        opened = target_open
    return {"windows": len(error), "xyz_mean_mm": float(error.mean()),
            "base_xyz_mean_mm": float(base_error.mean()),
            "waypoint_step_mean_mm": float((xyz.cpu() - data["waypoint_step"])
                                            .norm(dim=-1).mean() * 1000),
            "waypoint_rotation_mean_deg": (
                float((rotation.cpu() - data["waypoint_rotation_step"])
                      .norm(dim=-1).mean() * (180.0 / np.pi))
                if rotation is not None else None),
            "closed_targets": int(closed.sum()),
            "closed_recall": float((~predicted_open)[closed].float().mean())
            if bool(closed.any()) else None,
            "false_close_rate": float((~predicted_open)[opened].float().mean())
            if bool(opened.any()) else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--heatmap-checkpoint", type=Path, required=True)
    parser.add_argument("--goal-decoder", choices=("global_mean", "local_peak"),
                        default="global_mean")
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--action-mode", choices=("residual", "waypoint"),
                        default="residual")
    parser.add_argument("--gripper-mode", choices=("additive", "standalone"),
                        default="additive")
    parser.add_argument("--include-close-windows", action="store_true")
    parser.add_argument("--balanced-gripper-training", action="store_true")
    parser.add_argument("--learn-rotation", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(20260913)
    torch.set_num_threads(4)
    heatmap_checkpoint = load_torch(args.heatmap_checkpoint)
    if (heatmap_checkpoint.get("schema") != "eiwam.rlbench.contact-heatmap-probe.v1"
            or heatmap_checkpoint.get("source_split") != "train_0_to_63"
            or heatmap_checkpoint.get("test_used") is not False):
        raise ValueError("heatmap has not passed train-only provenance checks")
    heatmap = ContactHeatmap().cuda().eval()
    heatmap.load_state_dict(heatmap_checkpoint["state_dict"])
    for parameter in heatmap.parameters():
        parameter.requires_grad_(False)
    model_checkpoint = load_torch(args.adapter_checkpoint)
    model = make_model(model_checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    grid = int(model_checkpoint["ei_config"]["highres_query_grid_size"])
    dataset_args = dict(feature_cache_root=args.feature_cache_root,
                        spatial_cache_root=args.spatial_cache_root,
                        spatial_grid_size=16,
                        highres_spatial_cache_root=args.highres_spatial_cache_root,
                        highres_query_grid_size=grid)
    train_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["pick_and_lift"], **dataset_args)
    selection_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=["pick_and_lift"], **dataset_args)
    has_recovery = any(episode.episode_index >= 3000 for episode in train_data.episodes)
    train = make_features(train_data, model,
                          initial_goals(train_data, heatmap, heatmap_checkpoint,
                                        args.goal_decoder),
                          args.batch_size,
                          include_close_windows=args.include_close_windows)
    selection = make_features(
        selection_data, model,
        initial_goals(selection_data, heatmap, heatmap_checkpoint,
                      args.goal_decoder), args.batch_size,
        include_close_windows=args.include_close_windows)
    del model, heatmap
    torch.cuda.empty_cache()
    adapter = ContactGoalAdapter(args.action_mode, args.gripper_mode,
                                 args.learn_rotation).cuda()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.0003,
                                  weight_decay=0.001)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    closed_ids = torch.nonzero(train["target"][:, 6] < 0.5).flatten()
    open_ids = torch.nonzero(train["target"][:, 6] >= 0.5).flatten()
    if args.balanced_gripper_training and (not len(closed_ids) or not len(open_ids)):
        raise ValueError("balanced gripper training requires open and closed labels")
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(train["feature"]), (128,))
        features = train["feature"][ids].cuda().clone()
        # Train-only robustness to small localization errors at inference.
        goal_noise = torch.randn(len(ids), 3, device="cuda") * 0.01
        features[:, :3] += goal_noise / 0.25
        pose_noise = torch.randn(len(ids), 3, device="cuda") * (
            0.02 if args.action_mode == "waypoint" else 0.0)
        features[:, :3] -= pose_noise / 0.25
        base = train["base"][ids].cuda()
        target = train["target"][ids].cuda()
        output = adapter(features, base)
        xyz, grip = output[:2]
        if args.action_mode == "waypoint":
            waypoint = train["waypoint_step"][ids].cuda() - pose_noise / 16.0
            translation = (3.0 * F.smooth_l1_loss(
                xyz * 1000, waypoint * 1000, beta=3.0) +
                0.5 * F.smooth_l1_loss(
                    xyz * 1000, target[:, :3] * 1000, beta=3.0))
        else:
            translation = F.smooth_l1_loss(xyz * 1000, target[:, :3] * 1000,
                                           beta=3.0)
        rotation_loss = torch.zeros((), device="cuda")
        if args.learn_rotation:
            rotation = output[2]
            rotation_target = train["waypoint_rotation_step"][ids].cuda()
            rotation_loss = (3.0 * F.smooth_l1_loss(
                rotation * 100, rotation_target * 100, beta=3.0)
                + 0.5 * F.smooth_l1_loss(
                    rotation * 100, target[:, 3:6] * 100, beta=3.0))
        if args.balanced_gripper_training:
            grip_ids = torch.cat((closed_ids[torch.randint(len(closed_ids), (64,))],
                                  open_ids[torch.randint(len(open_ids), (64,))]))
            grip_features = train["feature"][grip_ids].cuda().clone()
            grip_features[:, :3] += torch.randn(128, 3, device="cuda") * 0.03
            grip_logit = adapter(grip_features,
                                 train["base"][grip_ids].cuda())[1]
            gripper_loss = F.binary_cross_entropy_with_logits(
                grip_logit, train["target"][grip_ids, 6].cuda())
        else:
            gripper_loss = F.binary_cross_entropy_with_logits(
                grip, target[:, 6], reduction="none")
            gripper_weight = torch.where(target[:, 6] < 0.5, 8.0, 1.0)
            gripper_loss = (gripper_loss * gripper_weight).mean()
        loss = translation + 1.5 * rotation_loss + 5.0 * gripper_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            train_metrics = evaluate(adapter, train)
            selection_metrics = evaluate(adapter, selection)
            action_metric = ("waypoint_step_mean_mm" if args.action_mode == "waypoint"
                             else "xyz_mean_mm")
            score = (selection_metrics[action_metric] +
                     (2.0 * selection_metrics["waypoint_rotation_mean_deg"]
                      if args.learn_rotation else 0.0) +
                     10.0 * (1.0 - selection_metrics["closed_recall"]) +
                     (1000.0 if args.balanced_gripper_training else 10.0)
                     * selection_metrics["false_close_rate"])
            row = {"step": step, "loss": float(loss.detach()),
                   "train": train_metrics, "selection": selection_metrics,
                   "selection_score": score}
            print(json.dumps(row), flush=True)
            history.append(row)
            if score < best:
                best = score
                torch.save({"schema": "eiwam.rlbench.contact-goal-adapter.v1",
                            "tasks": ["pick_and_lift"],
                            "source_split": ("train_0_to_63_plus_trainonly_recovery"
                                             if has_recovery else "train_0_to_63"),
                            "selection_split": "offline_64_to_71",
                            "test_used": False,
                            "action_mode": args.action_mode,
                            "gripper_mode": args.gripper_mode,
                            "include_close_windows": args.include_close_windows,
                            "balanced_gripper_training": args.balanced_gripper_training,
                            "learn_rotation": args.learn_rotation,
                            "heatmap_checkpoint": str(args.heatmap_checkpoint),
                            "goal_decoder": args.goal_decoder,
                            "base_adapter_checkpoint": str(args.adapter_checkpoint),
                            "state_dict": {key: value.detach().cpu()
                                           for key, value in adapter.state_dict().items()}},
                           args.output_dir / "contact_goal_adapter_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "eiwam.rlbench.contact-goal-adapter-summary.v1",
        "parameter_count": sum(p.numel() for p in adapter.parameters()),
        "train_windows": len(train["feature"]),
        "trainonly_recovery_included": has_recovery,
        "action_mode": args.action_mode,
        "goal_decoder": args.goal_decoder,
        "gripper_mode": args.gripper_mode,
        "include_close_windows": args.include_close_windows,
        "balanced_gripper_training": args.balanced_gripper_training,
        "learn_rotation": args.learn_rotation,
        "selection_windows": len(selection["feature"]),
        "best_score": best, "test_used": False,
        "history": history}, indent=2))


if __name__ == "__main__":
    main()
