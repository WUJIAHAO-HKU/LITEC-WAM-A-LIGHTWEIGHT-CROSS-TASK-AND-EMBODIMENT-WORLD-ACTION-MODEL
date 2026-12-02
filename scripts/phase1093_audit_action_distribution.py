#!/usr/bin/env python3
"""Audit Phase1088 train-action vs trajectory-route candidate distributions.

This is a read-only diagnostic.  It consumes only the declared RLBench train
split and reports aggregate statistics; it never touches validation/test data.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


TASK = "put_umbrella_in_umbrella_stand"


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("rlbench_action_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import action adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def latent_route_actions(payload, adapter) -> np.ndarray:
    poses = np.asarray(payload["ee_pose"], dtype=np.float32)
    gripper = np.asarray(payload["gripper"], dtype=np.float32)
    result = []
    for index in range(len(poses)):
        next_index = min(index + 1, len(poses) - 1)
        absolute = np.concatenate([poses[next_index], [gripper[next_index]]])
        result.append(adapter.absolute_action_to_latent(absolute, poses[index]))
    return np.asarray(result, dtype=np.float32)


def chunks(actions: np.ndarray, horizon: int, interval: int) -> tuple[np.ndarray, np.ndarray]:
    if len(actions) < 1:
        return np.empty((0, horizon * actions.shape[-1]), np.float32), np.empty(0, np.int64)
    starts = np.arange(len(actions), dtype=np.int64)
    offsets = np.arange(horizon, dtype=np.int64) * interval
    indices = np.minimum(starts[:, None] + offsets[None, :], len(actions) - 1)
    return actions[indices].reshape(len(starts), -1), starts


def transitions(actions: np.ndarray) -> tuple[int, int]:
    grip = actions[:, 6]
    closed = np.flatnonzero(grip < 0.5)
    close_at = int(closed[0]) if len(closed) else len(grip)
    reopened = np.flatnonzero((np.arange(len(grip)) > close_at) & (grip >= 0.5))
    release_at = int(reopened[0]) if len(reopened) else len(grip)
    return close_at, release_at


def metrics(values: np.ndarray) -> dict[str, float | int]:
    absolute = np.abs(np.asarray(values, dtype=np.float64))
    return {
        "samples": int(len(absolute)),
        "mean_abs_z": float(absolute.mean()),
        "p95_abs_z": float(np.quantile(absolute, 0.95)),
        "p99_abs_z": float(np.quantile(absolute, 0.99)),
        "max_abs_z": float(absolute.max()),
        "fraction_abs_z_gt_3": float((absolute > 3.0).mean()),
        "fraction_abs_z_gt_5": float((absolute > 5.0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--route-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    contract = manifest["offline_split_contract"]
    if contract.get("official_validation_data_used") or contract.get("sealed_test_data_used"):
        raise RuntimeError("audit requires a train-only manifest")
    temporal = manifest["temporal_contract"]
    horizon = int(temporal["horizon"])
    interval = int(temporal["frame_interval"])
    action_mean = np.asarray(manifest["normalization"]["train"]["action_mean"], np.float32)
    action_std = np.maximum(
        np.asarray(manifest["normalization"]["train"]["action_std"], np.float32), 1e-6
    )
    adapter = load_adapter(args.adapter)

    import torch

    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # torch<2.0 on the RLBench runtime image
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
    expert_norm = checkpoint["normalization"]
    expert_mean = np.asarray(expert_norm["action_mean"], np.float32).reshape(-1)
    expert_scale = np.asarray(expert_norm["action_scale"], np.float32).reshape(-1)

    converted_root = Path(manifest["converted_root"])
    train_rows = [
        row for row in manifest["episodes"]
        if row["task"] == TASK and row["split"] == "train"
    ]
    raw_demo_chunks, route_chunks = [], []
    phase_route: dict[str, list[np.ndarray]] = {"pregrasp": [], "carry": [], "postrelease": []}
    episode_rows = []
    for row in train_rows:
        episode_index = int(row["episode_index"])
        demo_actions = np.asarray(
            np.load(converted_root / row["relative_path"] / "actions.npy"), np.float32
        )
        normalized_demo = (demo_actions - action_mean) / action_std
        demo_chunk, _ = chunks(normalized_demo, horizon, interval)
        raw_demo_chunks.append(demo_chunk)

        route_path = (
            args.route_root / TASK / f"variation{int(row['variation'])}"
            / f"episode{episode_index}.npz"
        )
        with np.load(route_path, allow_pickle=False) as payload:
            route_actions = latent_route_actions(payload, adapter)
        normalized_route = (route_actions - action_mean) / action_std
        route_chunk, starts = chunks(normalized_route, horizon, interval)
        route_chunks.append(route_chunk)
        close_at, release_at = transitions(route_actions)
        phase_names = np.where(starts < close_at, "pregrasp", np.where(starts < release_at, "carry", "postrelease"))
        for phase in phase_route:
            phase_route[phase].append(route_chunk[phase_names == phase])
        episode_rows.append({
            "episode_index": episode_index,
            "converted_frames": int(len(demo_actions)),
            "route_frames": int(len(route_actions)),
            "route_close_index": close_at,
            "route_release_index": release_at,
        })

    demo = np.concatenate(raw_demo_chunks)
    route = np.concatenate(route_chunks)
    demo_expert_z = (demo - expert_mean) / expert_scale
    route_expert_z = (route - expert_mean) / expert_scale
    output = {
        "schema": "sparseroute-wam.phase1093-action-distribution-audit.v1",
        "task": TASK,
        "source_split": "train",
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "episodes": len(train_rows),
        "horizon": horizon,
        "frame_interval": interval,
        "demo_under_phase1088_expert_normalizer": metrics(demo_expert_z),
        "route_under_phase1088_expert_normalizer": metrics(route_expert_z),
        "route_by_phase_under_phase1088_expert_normalizer": {
            phase: metrics((np.concatenate(values) - expert_mean) / expert_scale)
            for phase, values in phase_route.items() if sum(map(len, values))
        },
        "expert_normalizer_mean_max_abs_difference_from_demo": {
            "mean": float(np.max(np.abs(expert_mean - demo.mean(axis=0)))),
            "scale": float(np.max(np.abs(expert_scale - np.maximum(demo.std(axis=0), 1e-5)))),
        },
        "episode_lengths": episode_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
