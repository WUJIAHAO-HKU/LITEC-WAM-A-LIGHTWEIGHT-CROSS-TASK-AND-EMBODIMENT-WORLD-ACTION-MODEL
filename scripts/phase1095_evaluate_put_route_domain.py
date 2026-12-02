#!/usr/bin/env python3
"""Evaluate Phase1088 on train-only trajectory-route RGB/action sequences."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch


TASK = "put_umbrella_in_umbrella_stand"


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("rlbench_action_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import action adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def latent_actions(payload, adapter) -> np.ndarray:
    poses = np.asarray(payload["ee_pose"], np.float32)
    gripper = np.asarray(payload["gripper"], np.float32)
    values = []
    for index in range(len(poses)):
        nxt = min(index + 1, len(poses) - 1)
        absolute = np.concatenate((poses[nxt], [gripper[nxt]])).astype(np.float32)
        values.append(adapter.absolute_action_to_latent(absolute, poses[index]))
    return np.asarray(values, np.float32)


def transitions(actions: np.ndarray) -> tuple[int, int]:
    gripper = actions[:, 6]
    closed = np.flatnonzero(gripper < 0.5)
    close_at = int(closed[0]) if len(closed) else len(gripper)
    opened = np.flatnonzero((np.arange(len(gripper)) > close_at) & (gripper >= 0.5))
    release_at = int(opened[0]) if len(opened) else len(gripper)
    return close_at, release_at


def image_features(backbone, images: np.ndarray, device: torch.device, batch: int) -> np.ndarray:
    chunks = []
    for start in range(0, len(images), batch):
        tensor = (
            torch.from_numpy(np.asarray(images[start : start + batch], np.uint8).copy())
            .permute(0, 3, 1, 2).float().div(127.5).sub(1.0).to(device)
        )
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            chunks.append(backbone.visual(tensor).float().cpu())
    return torch.cat(chunks).numpy().astype(np.float32)


def balanced_accuracy(expected: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    scores = []
    for label in range(classes):
        mask = expected == label
        if np.any(mask):
            scores.append(float(np.mean(predicted[mask] == label)))
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    sys.path.insert(0, str(root / "src"))
    from train_eiwam_arx5 import build_backbone, load_torch
    from sparseroute_wam.models.put_dualview_delta_expert import PutDualViewDeltaRuntime

    manifest = json.loads(args.manifest.read_text())
    contract = manifest["offline_split_contract"]
    if contract.get("official_validation_used") or contract.get("sealed_test_used"):
        raise RuntimeError("route-domain evaluation requires train-only data")
    temporal = manifest["temporal_contract"]
    horizon = int(temporal["horizon"])
    interval = int(temporal["frame_interval"])
    future_span = horizon * interval
    action_mean = np.asarray(manifest["normalization"]["train"]["action_mean"], np.float32)
    action_std = np.asarray(manifest["normalization"]["train"]["action_std"], np.float32)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    backbone = build_backbone(load_torch(Path(manifest["base_checkpoint"]))).to(device).eval()
    runtime = PutDualViewDeltaRuntime(args.expert, device)
    adapter = load_adapter(args.adapter)

    visuals, action_chunks, phases, releases, episode_ids, timesteps = [], [], [], [], [], []
    rows = [row for row in manifest["episodes"] if row["task"] == TASK and row["split"] == "train"]
    for row in rows:
        episode_index = int(row["episode_index"])
        path = args.route_root / TASK / f"variation{int(row['variation'])}" / f"episode{episode_index}.npz"
        with np.load(path, allow_pickle=False) as payload:
            front = np.asarray(payload["front_rgb"], np.uint8)
            wrist = np.asarray(payload["wrist_rgb"], np.uint8)
            actions = latent_actions(payload, adapter)
        front_features = image_features(backbone, front, device, args.batch)
        wrist_features = image_features(backbone, wrist, device, args.batch)
        features = np.stack((front_features, wrist_features), axis=1)
        close_at, release_at = transitions(actions)
        for timestep in range(0, max(len(features) - future_span, 0), args.stride):
            current = features[timestep]
            visuals.append(np.concatenate((current.reshape(-1), (current - features[0]).reshape(-1))))
            indices = timestep + np.arange(horizon) * interval
            action_chunks.append(((actions[indices] - action_mean) / action_std).reshape(-1))
            phases.append(0 if timestep < close_at else 1 if timestep < release_at else 2)
            releases.append(float(timestep < release_at <= timestep + future_span))
            episode_ids.append(episode_index)
            timesteps.append(timestep)

    visual = torch.from_numpy(np.asarray(visuals, np.float32)).to(device)
    actions = torch.from_numpy(np.asarray(action_chunks, np.float32)).to(device)
    visual_z = (visual - runtime.visual_mean) / runtime.visual_scale
    action_z = (actions - runtime.action_mean) / runtime.action_scale
    predicted_phase, release_probability = [], []
    with torch.inference_mode():
        for start in range(0, len(visual), args.batch):
            _, phase_logits, release_logits, _, _ = runtime.model(
                visual_z[start : start + args.batch], action_z[start : start + args.batch]
            )
            predicted_phase.append(phase_logits.argmax(dim=-1).cpu())
            release_probability.append(torch.sigmoid(release_logits).cpu())
    predicted_phase = torch.cat(predicted_phase).numpy()
    release_probability = torch.cat(release_probability).numpy()
    expected_phase = np.asarray(phases, np.int64)
    expected_release = np.asarray(releases, np.int64)
    predicted_release = release_probability >= 0.5
    confusion = np.zeros((3, 3), np.int64)
    for expected, predicted in zip(expected_phase, predicted_phase):
        confusion[int(expected), int(predicted)] += 1
    release_confusion = np.zeros((2, 2), np.int64)
    for expected, predicted in zip(expected_release, predicted_release):
        release_confusion[int(expected), int(predicted)] += 1
    output = {
        "schema": "sparseroute-wam.phase1095-put-route-domain-evaluation.v1",
        "task": TASK,
        "source_split": "train",
        "episodes": len(rows),
        "samples": len(expected_phase),
        "phase_balanced_accuracy": balanced_accuracy(expected_phase, predicted_phase, 3),
        "phase_confusion_expected_rows_predicted_columns": confusion.tolist(),
        "release_balanced_accuracy": balanced_accuracy(expected_release, predicted_release, 2),
        "release_confusion_expected_rows_predicted_columns": release_confusion.tolist(),
        "positive_release_mean_probability": float(release_probability[expected_release == 1].mean()),
        "negative_release_mean_probability": float(release_probability[expected_release == 0].mean()),
        "visual_mean_abs_z": float(visual_z.abs().mean().item()),
        "visual_fraction_abs_z_gt_3": float((visual_z.abs() > 3).float().mean().item()),
        "action_mean_abs_z": float(action_z.abs().mean().item()),
        "action_fraction_abs_z_gt_3": float((action_z.abs() > 3).float().mean().item()),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "simulator_privileged_state_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
