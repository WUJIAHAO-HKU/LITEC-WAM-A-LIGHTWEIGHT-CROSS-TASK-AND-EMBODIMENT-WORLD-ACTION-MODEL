#!/usr/bin/env python3
"""Train a compact dual-view first-contact acquisition head for RLBench Plug.

For every frame in a successful train-only replay, the expert predicts the
remaining SE(3) motion to that episode's first future dual-contact pose rather
than to the later release pose.  This makes the action target match the runtime
termination event.  Simulator contact/geometry remains training-only
supervision; deployment consumes RGB-D and the observed EE pose only.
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


def load_data(root: Path):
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
            detected_sequence = np.asarray(sample["detected"], bool)
            dual_contact = detected_sequence.all(axis=1)
            contact_indices = np.flatnonzero(dual_contact)
            if not contact_indices.size:
                continue
            episode_count += 1
            for index in range(len(sample["source_frame"])):
                future_contact = contact_indices[contact_indices >= index]
                if not future_contact.size:
                    continue
                pose = np.asarray(sample["ee_pose"][index], np.float32)
                target_index = int(future_contact[0])
                target_pose = np.asarray(sample["ee_pose"][target_index], np.float32)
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
                values["detected"].append(np.asarray(sample["detected"][index], np.float32))
                values["episode"].append(episode)
                values["frames_to_release"].append(target_index - index)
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
    near_contact_weight: float = 0.0,
) -> PlugContactServo:
    set_deterministic(seed)
    model = PlugContactServo().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-4)
    front, wrist, state, motion, geometry, detected, frames_to_contact = data
    ids = torch.from_numpy(np.flatnonzero(train_mask)).long()
    labels = detected[ids]
    sampling = 1.0 + 2.0 * labels.any(1).float() + 3.0 * labels.all(1).float()
    if near_contact_weight > 0.0:
        approach = (
            (frames_to_contact[ids] > 0)
            & (frames_to_contact[ids] <= 8)
        ).float()
        sampling = sampling + float(near_contact_weight) * approach
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        selected = ids[torch.multinomial(sampling, min(128, len(ids)), True, generator=generator)]
        f = front[selected].cuda(non_blocking=True).clone()
        w = wrist[selected].cuda(non_blocking=True).clone()
        s = state[selected].cuda(non_blocking=True)
        y_motion = motion[selected].cuda(non_blocking=True)
        y_geometry = geometry[selected].cuda(non_blocking=True)
        y_detected = detected[selected].cuda(non_blocking=True)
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
    front, wrist, state, _, _, _, _ = data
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
    decision = probability >= 0.5
    per_sensor = [balanced_accuracy(detected[:, i] >= 0.5, decision[:, i]) for i in range(2)]
    both_target = np.all(detected >= 0.5, axis=1)
    both_prediction = np.all(decision, axis=1)
    return {
        "samples": int(len(prediction)),
        "near_release_samples": int(near.sum()),
        "translation_mean_mm": float(translation.mean()),
        "translation_p90_mm": float(np.percentile(translation, 90)),
        "near_release_translation_mean_mm": float(translation[near].mean()),
        "near_release_translation_p90_mm": float(np.percentile(translation[near], 90)),
        "rotation_mean_deg": float(rotation.mean()),
        "near_release_rotation_mean_deg": float(rotation[near].mean()),
        "sensor_balanced_accuracy": per_sensor,
        "both_contact_balanced_accuracy": balanced_accuracy(both_target, both_prediction),
        "both_contact_positive_recall": float(
            np.mean(both_prediction[both_target]) if both_target.any() else 0.0
        ),
        "both_contact_false_positive_rate": float(
            np.mean(both_prediction[~both_target]) if (~both_target).any() else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--near-contact-weight", type=float, default=0.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    front, wrist, state, motion, geometry, detected, episode, distance, episodes = load_data(
        args.data_root
    )
    data = (
        front, wrist, state, motion, geometry, detected,
        torch.from_numpy(distance).long(),
    )
    fold_rows = []
    all_translation, all_rotation = [], []
    for fold in range(4):
        train_mask = episode % 4 != fold
        ids = np.flatnonzero(~train_mask)
        if not len(ids):
            print(json.dumps({"fold": fold, "skipped": "no_validation_episodes"}), flush=True)
            continue
        model = train_model(
            data, train_mask, args.steps, 20261101 + fold,
            args.near_contact_weight,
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
        all_translation.append(row["near_release_translation_mean_mm"])
        all_rotation.append(row["near_release_rotation_mean_deg"])
        print(json.dumps(row), flush=True)

    full = train_model(
        data, np.ones(len(episode), bool), args.steps, 20261109,
        args.near_contact_weight,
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
            "two_prong_positions", "two_hole_positions", "two_contact_events"
        ],
        "motion_target": "first_future_dual_contact_ee_pose",
        "near_contact_sampling_weight": float(args.near_contact_weight),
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
        "parameter_count": int(checkpoint["parameter_count"]),
        "optimization_episode_indices": [0, 63],
        "motion_target": "first_future_dual_contact_ee_pose",
        "near_contact_sampling_weight": float(args.near_contact_weight),
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
