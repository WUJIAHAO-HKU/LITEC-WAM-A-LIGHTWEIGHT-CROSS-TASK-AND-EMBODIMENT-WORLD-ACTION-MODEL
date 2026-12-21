#!/usr/bin/env python3
"""Train a compact dual-view release-readiness expert for RLBench Plug.

The expert predicts the remaining SE(3) motion to the successful release pose,
explicit prong/hole alignment residuals, and whether the successful trajectory
is inside a short learned release window.  Unlike a raw contact detector, the
gate is supervised by temporal distance to the demonstrated successful release
event.  Simulator geometry and event timing are training-only supervision;
deployment consumes RGB-D and the observed EE pose only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import train_phase1293_plug_terminal_residual as terminal  # noqa: E402


TRANSLATION_SCALE = np.float32(0.10)
ROTATION_SCALE = np.float32(0.50)
GEOMETRY_SCALE = np.float32(0.10)


def quaternion_relative_rotvec(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return xyzw target * inverse(current) as an axis-angle vector."""
    current = np.asarray(current, np.float64)
    target = np.asarray(target, np.float64)
    current /= max(float(np.linalg.norm(current)), 1e-12)
    target /= max(float(np.linalg.norm(target)), 1e-12)
    x1, y1, z1, w1 = target
    x2, y2, z2, w2 = -current[0], -current[1], -current[2], current[3]
    relative = np.asarray([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])
    relative /= max(float(np.linalg.norm(relative)), 1e-12)
    if relative[3] < 0:
        relative = -relative
    vector_norm = float(np.linalg.norm(relative[:3]))
    if vector_norm < 1e-10:
        return np.zeros(3, np.float32)
    angle = 2.0 * math.atan2(vector_norm, float(relative[3]))
    return (relative[:3] / vector_norm * angle).astype(np.float32)


class PlugContactServo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = terminal.ViewEncoder()
        self.wrist = terminal.ViewEncoder()
        self.trunk = nn.Sequential(
            nn.Linear(48 * 4 * 4 * 2 + 7, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Dropout(0.05), nn.Linear(256, 128), nn.SiLU(),
        )
        self.motion = nn.Linear(128, 6)
        self.geometry = nn.Linear(128, 6)
        self.detect = nn.Linear(128, 2)

    def forward(
        self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.trunk(torch.cat((self.front(front), self.wrist(wrist), state), 1))
        return self.motion(hidden), self.geometry(hidden), self.detect(hidden)


def load_data(root: Path, ready_window: int):
    values = {key: [] for key in (
        "front", "wrist", "state", "motion", "geometry", "detected",
        "episode", "frames_to_release",
    )}
    paths = sorted(root.glob("shard_*/episode_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no phase1301 shards under {root}")
    episode_count = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            if not bool(sample["exact_replay_success"]):
                continue
            episode = int(sample["episode_index"])
            episode_count += 1
            for index in range(len(sample["source_frame"])):
                pose = np.asarray(sample["ee_pose"][index], np.float32)
                target_pose = np.asarray(sample["route_final_ee_pose"][index], np.float32)
                values["front"].append(terminal.view_tensor(
                    sample["front_rgb"][index], sample["front_point_cloud"][index], pose, False
                ))
                values["wrist"].append(terminal.view_tensor(
                    sample["wrist_rgb"][index], sample["wrist_point_cloud"][index], pose, True
                ))
                state = np.concatenate(
                    ((pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE, pose[3:7])
                ).astype(np.float32)
                motion = np.concatenate((
                    (target_pose[:3] - pose[:3]) / TRANSLATION_SCALE,
                    quaternion_relative_rotvec(pose[3:7], target_pose[3:7]) / ROTATION_SCALE,
                )).astype(np.float32)
                geometry = np.concatenate((
                    np.asarray(sample["center_residual"][index], np.float32) / GEOMETRY_SCALE,
                    np.asarray(sample["pair_rotation_vector"][index], np.float32) / ROTATION_SCALE,
                ))
                values["state"].append(state)
                values["motion"].append(motion)
                values["geometry"].append(geometry)
                frames_to_release = int(sample["frames_to_release"][index])
                ready = np.float32(frames_to_release <= ready_window)
                # Keep the two-logit checkpoint interface used by the runtime,
                # but make both outputs represent the same release-ready event.
                values["detected"].append(np.full(2, ready, np.float32))
                values["episode"].append(episode)
                values["frames_to_release"].append(frames_to_release)
    if episode_count < 8:
        raise RuntimeError(f"too few successful replay episodes: {episode_count}")
    tensors = tuple(
        torch.from_numpy(np.stack(values[key]).astype(np.float32))
        for key in ("front", "wrist", "state", "motion", "geometry", "detected")
    )
    return tensors + (
        np.asarray(values["episode"], np.int64),
        np.asarray(values["frames_to_release"], np.int64),
        episode_count,
    )


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_model(
    data, train_mask: np.ndarray, steps: int, seed: int,
    ready_weight: float = 20.0,
) -> PlugContactServo:
    set_deterministic(seed)
    model = PlugContactServo().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-4)
    front, wrist, state, motion, geometry, detected = data
    # The train-only set is small enough to cache in VRAM.  Repeated advanced
    # indexing on CPU dominated wall time and left the GPU mostly idle.
    front_device = front.cuda(non_blocking=True)
    wrist_device = wrist.cuda(non_blocking=True)
    state_device = state.cuda(non_blocking=True)
    motion_device = motion.cuda(non_blocking=True)
    geometry_device = geometry.cuda(non_blocking=True)
    detected_device = detected.cuda(non_blocking=True)
    ids = torch.from_numpy(np.flatnonzero(train_mask)).long()
    labels = detected[ids]
    sampling = 1.0 + float(ready_weight) * labels[:, 0].float()
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        selected = ids[
            torch.multinomial(
                sampling, min(128, len(ids)), True, generator=generator
            )
        ].cuda(non_blocking=True)
        f = front_device[selected].clone()
        w = wrist_device[selected].clone()
        s = state_device[selected]
        y_motion = motion_device[selected]
        y_geometry = geometry_device[selected]
        y_detected = detected_device[selected]
        brightness = (0.94 + 0.12 * torch.rand(
            (len(selected), 1, 1, 1), generator=generator
        )).cuda()
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        prediction, predicted_geometry, logits = model(f, w, s)
        translation = F.smooth_l1_loss(prediction[:, :3], y_motion[:, :3], beta=0.03)
        rotation = F.smooth_l1_loss(prediction[:, 3:], y_motion[:, 3:], beta=0.03)
        center = F.smooth_l1_loss(
            predicted_geometry[:, :3], y_geometry[:, :3], beta=0.03
        )
        pair = F.smooth_l1_loss(
            predicted_geometry[:, 3:], y_geometry[:, 3:], beta=0.03
        )
        contact = F.binary_cross_entropy_with_logits(logits, y_detected)
        loss = translation + 0.5 * rotation + 0.5 * center + 0.25 * pair + 0.5 * contact
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model: PlugContactServo, data, ids: np.ndarray):
    front, wrist, state, _, _, _ = data
    outputs = [[], [], []]
    for start in range(0, len(ids), 256):
        selected = torch.from_numpy(ids[start:start + 256]).long()
        batch = model(
            front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()
        )
        for destination, value in zip(outputs, batch):
            destination.append(value.cpu())
    return tuple(torch.cat(value).numpy() for value in outputs)


def balanced_accuracy(target: np.ndarray, prediction: np.ndarray) -> float:
    values = []
    for label in (False, True):
        mask = target == label
        if mask.any():
            values.append(float(np.mean(prediction[mask] == label)))
    return float(np.mean(values))


def metrics(prediction, expected, detected_logits, detected, near: np.ndarray) -> dict:
    translation = np.linalg.norm(
        (prediction[:, :3] - expected[:, :3]) * TRANSLATION_SCALE, axis=1
    ) * 1000.0
    rotation = np.linalg.norm(
        (prediction[:, 3:] - expected[:, 3:]) * ROTATION_SCALE, axis=1
    ) * 180.0 / np.pi
    probability = 1.0 / (1.0 + np.exp(-np.clip(detected_logits, -20, 20)))
    ready_probability = probability.min(axis=1)
    ready_target = detected[:, 0] >= 0.5
    ready_prediction = ready_probability >= 0.5
    true_positive = ready_prediction & ready_target
    return {
        "samples": int(len(prediction)),
        "near_release_samples": int(near.sum()),
        "translation_mean_mm": float(translation.mean()),
        "translation_p90_mm": float(np.percentile(translation, 90)),
        "near_release_translation_mean_mm": float(translation[near].mean()),
        "near_release_translation_p90_mm": float(np.percentile(translation[near], 90)),
        "rotation_mean_deg": float(rotation.mean()),
        "near_release_rotation_mean_deg": float(rotation[near].mean()),
        "release_ready_balanced_accuracy": balanced_accuracy(
            ready_target, ready_prediction
        ),
        "release_ready_positive_recall": float(
            np.mean(ready_prediction[ready_target]) if ready_target.any() else 0.0
        ),
        "release_ready_false_positive_rate": float(
            np.mean(ready_prediction[~ready_target]) if (~ready_target).any() else 0.0
        ),
        "release_ready_precision": float(
            true_positive.sum() / max(int(ready_prediction.sum()), 1)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--ready-window", type=int, default=1)
    parser.add_argument("--ready-weight", type=float, default=20.0)
    args = parser.parse_args()
    if args.ready_window < 0:
        raise ValueError("--ready-window must be non-negative")
    if args.ready_weight < 0.0:
        raise ValueError("--ready-weight must be non-negative")
    args.out.mkdir(parents=True, exist_ok=True)
    front, wrist, state, motion, geometry, detected, episode, distance, episodes = load_data(
        args.data_root, args.ready_window
    )
    data = (front, wrist, state, motion, geometry, detected)
    fold_rows = []
    oof_probability = np.full(len(episode), np.nan, np.float32)
    all_translation, all_rotation = [], []
    for fold in range(4):
        train_mask = episode % 4 != fold
        ids = np.flatnonzero(~train_mask)
        if not len(ids):
            print(json.dumps({"fold": fold, "skipped": "no_validation_episodes"}), flush=True)
            continue
        model = train_model(
            data, train_mask, args.steps, 20261101 + fold,
            args.ready_weight,
        )
        prediction, predicted_geometry, logits = predict(model, data, ids)
        row = metrics(
            prediction, motion[ids].numpy(), logits, detected[ids].numpy(),
            distance[ids] <= 8,
        )
        geometry_error = np.linalg.norm(
            (predicted_geometry[:, :3] - geometry[ids, :3].numpy()) * GEOMETRY_SCALE,
            axis=1,
        ) * 1000.0
        row.update({
            "fold": fold,
            "validation_episodes": int(len(np.unique(episode[ids]))),
            "geometry_center_mean_mm": float(geometry_error.mean()),
        })
        fold_rows.append(row)
        probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        oof_probability[ids] = probability.min(axis=1)
        all_translation.append(row["near_release_translation_mean_mm"])
        all_rotation.append(row["near_release_rotation_mean_deg"])
        print(json.dumps(row), flush=True)

    ready_target = detected[:, 0].numpy() >= 0.5
    threshold_rows = []
    for threshold in (0.50, 0.75, 0.90, 0.95, 0.99, 0.995):
        prediction = oof_probability >= threshold
        true_positive = prediction & ready_target
        threshold_rows.append({
            "threshold": threshold,
            "balanced_accuracy": balanced_accuracy(ready_target, prediction),
            "precision": float(true_positive.sum() / max(int(prediction.sum()), 1)),
            "recall": float(
                np.mean(prediction[ready_target]) if ready_target.any() else 0.0
            ),
            "false_positive_rate": float(
                np.mean(prediction[~ready_target]) if (~ready_target).any() else 0.0
            ),
            "detections": int(prediction.sum()),
        })

    full = train_model(
        data, np.ones(len(episode), bool), args.steps, 20261109,
        args.ready_weight,
    )
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-contact-servo.v1",
        "state_dict": full.cpu().state_dict(),
        "parameter_count": sum(p.numel() for p in full.parameters()),
        "translation_scale": float(TRANSLATION_SCALE),
        "rotation_scale": float(ROTATION_SCALE),
        "geometry_scale": float(GEOMETRY_SCALE),
        "training_episode_indices": [0, 63],
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "training_only_privileged_labels": [
            "two_prong_positions", "two_hole_positions",
            "successful_release_event_timing"
        ],
        "motion_target": "successful_release_pose",
        "gate_target": "successful_release_readiness",
        "release_ready_window_frames": int(args.ready_window),
        "release_ready_sampling_weight": float(args.ready_weight),
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_contact_servo.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-contact-servo-cv.v1",
        "episodes": episodes,
        "samples": len(episode),
        "folds": fold_rows,
        "mean_cv_near_release_translation_mm": float(np.mean(all_translation)),
        "mean_cv_near_release_rotation_deg": float(np.mean(all_rotation)),
        "motion_target": "successful_release_pose",
        "gate_target": "successful_release_readiness",
        "release_ready_window_frames": int(args.ready_window),
        "release_ready_sampling_weight": float(args.ready_weight),
        "oof_threshold_metrics": threshold_rows,
        "parameter_count": int(checkpoint["parameter_count"]),
        "optimization_episode_indices": [0, 63],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
