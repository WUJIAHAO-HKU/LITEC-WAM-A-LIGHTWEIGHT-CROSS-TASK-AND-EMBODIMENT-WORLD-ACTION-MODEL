#!/usr/bin/env python3
"""Fit a train-only affine first-step gripper calibration for EI-WAM."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


def episode_pass(error: np.ndarray, names: list[str], threshold: float) -> float:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for name, value in zip(names, error <= threshold):
        grouped[name].append(bool(value))
    return float(
        np.mean([np.mean(values) >= 0.95 for values in grouped.values()])
    )


def candidate_metrics(
    prediction: np.ndarray, y: np.ndarray, names: list[str]
) -> dict:
    error = np.abs(prediction - y)
    return {
        "mae_metres": float(error.mean()),
        "pass_0.5mm": float((error <= 0.0005).mean()),
        "pass_1mm": float((error <= 0.001).mean()),
        "pass_2mm": float((error <= 0.002).mean()),
        "episode_95pct_pass_0.5mm": episode_pass(error, names, 0.0005),
        "episode_95pct_pass_1mm": episode_pass(error, names, 0.001),
        "episode_95pct_pass_2mm": episode_pass(error, names, 0.002),
    }


def score(row: dict) -> tuple[float, ...]:
    return (
        row["episode_95pct_pass_2mm"],
        row["pass_2mm"],
        row["episode_95pct_pass_1mm"],
        row["pass_1mm"],
        row["episode_95pct_pass_0.5mm"],
        row["pass_0.5mm"],
        -row["mae_metres"],
    )


def fit_codebook(values: np.ndarray, clusters: int) -> np.ndarray:
    centres = np.quantile(values, (np.arange(clusters) + 0.5) / clusters)
    for _ in range(100):
        labels = np.abs(values[:, None] - centres[None]).argmin(axis=1)
        updated = np.asarray(
            [
                values[labels == index].mean()
                if np.any(labels == index)
                else centres[index]
                for index in range(clusters)
            ]
        )
        if np.allclose(updated, centres, atol=1e-10, rtol=0.0):
            break
        centres = updated
    return np.sort(centres)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--max-windows", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--state-mode", default="calibrated-derived")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    base_payload = load_torch(args.base_checkpoint)
    adapter_payload = load_torch(args.adapter_checkpoint)
    expected_sha = adapter_payload["base_checkpoint_sha256"]
    actual_sha = EmbodimentIsolatedSparseRouteWAM.file_sha256(args.base_checkpoint)
    if actual_sha != expected_sha:
        raise ValueError("adapter/base checkpoint SHA256 mismatch")
    model = EmbodimentIsolatedSparseRouteWAM(
        build_backbone(base_payload), **adapter_payload["ei_config"]
    )
    model.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    dataset = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split="train",
        tasks=[args.task],
        feature_cache_root=args.feature_cache_root,
        feature_cache_mmap=True,
        available_cache_only=True,
        state_mode=args.state_mode,
        max_windows=args.max_windows,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    action_mean = torch.tensor(dataset.normalizer.action_mean, device=device)
    action_std = torch.tensor(dataset.normalizer.action_std, device=device)
    predictions = []
    targets = []
    current_grippers = []
    current_gripper_velocities = []
    episode_names: list[str] = []
    state_mean = torch.tensor(dataset.normalizer.state_mean, device=device)
    state_std = torch.tensor(dataset.normalizer.state_std, device=device)
    for raw in loader:
        batch = move_batch(raw, device)
        context = model.encode_arx5_context(batch)
        anchor = model.arx5_action_anchor(context).reshape(
            context.shape[0], model.horizon, model.latent_action_dim
        )
        normalized = model.arx5_action_codec.decode(anchor)
        native = normalized * action_std + action_mean
        predictions.append(native[:, 0, 6].float().cpu().numpy())
        targets.append(batch["future_actions_raw"][:, 0, 6].float().cpu().numpy())
        native_state = batch["robot_state"] * state_std + state_mean
        current_grippers.append(native_state[:, -1, 12].float().cpu().numpy())
        current_gripper_velocities.append(
            native_state[:, -1, 13].float().cpu().numpy()
        )
        episode_names.extend(raw["episode_name"])
    x = np.concatenate(predictions).astype(np.float64)
    y = np.concatenate(targets).astype(np.float64)
    current = np.concatenate(current_grippers).astype(np.float64)
    current_velocity = np.concatenate(current_gripper_velocities).astype(np.float64)
    mean_x = float(x.mean())
    mean_y = float(y.mean())
    variance_x = float(np.mean(np.square(x - mean_x)))
    covariance = float(np.mean((x - mean_x) * (y - mean_y)))
    ols_scale = covariance / max(variance_x, 1e-12)
    ols_bias = mean_y - ols_scale * mean_x
    residual = y - x
    candidates = []
    for name, scale, bias in (
        ("identity", 1.0, 0.0),
        ("mean_bias", 1.0, float(residual.mean())),
        ("median_bias", 1.0, float(np.median(residual))),
        ("least_squares_affine", ols_scale, ols_bias),
    ):
        row = candidate_metrics(scale * x + bias, y, episode_names)
        row.update(
            {"name": name, "type": "affine", "scale": float(scale), "bias": float(bias)}
        )
        candidates.append(row)
    for name, design, feature_names in (
        (
            "state_conditioned_affine",
            np.column_stack((x, current, np.ones_like(x))),
            ["prediction", "current_gripper", "bias"],
        ),
        (
            "state_velocity_conditioned_affine",
            np.column_stack((x, current, current_velocity, np.ones_like(x))),
            ["prediction", "current_gripper", "current_gripper_velocity", "bias"],
        ),
    ):
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        row = candidate_metrics(design @ coefficients, y, episode_names)
        row.update(
            {
                "name": name,
                "type": "state_conditioned_affine",
                "feature_names": feature_names,
                "coefficients": coefficients.tolist(),
            }
        )
        candidates.append(row)
    for clusters in (2, 3, 4, 5, 6, 8):
        centres = fit_codebook(y, clusters)
        labels = np.abs(x[:, None] - centres[None]).argmin(axis=1)
        row = candidate_metrics(centres[labels], y, episode_names)
        row.update(
            {
                "name": f"nearest_codebook_k{clusters}",
                "type": "nearest_codebook",
                "centres": centres.tolist(),
            }
        )
        candidates.append(row)
    selected = max(candidates, key=score)
    payload = {
        "schema": "sparseroute-wam.arx5-gripper-calibration.v1",
        "fit_split": "train",
        "fit_target": "first_future_action_gripper_width_metres",
        "selection_policy": (
            "maximize train episode-95 2mm then window 2mm, repeat at 1mm/0.5mm, "
            "then minimize MAE"
        ),
        "task": args.task,
        "windows": int(x.size),
        "state_mode": args.state_mode,
        "adapter_checkpoint": str(args.adapter_checkpoint.resolve()),
        "candidates": candidates,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
