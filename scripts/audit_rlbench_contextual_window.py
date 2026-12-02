#!/usr/bin/env python3
"""Assert a contextual recovery window matches the deployed visual history."""

from __future__ import annotations

import argparse
import json

import numpy as np

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    args = parser.parse_args()
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["reach_target"],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root,
        spatial_grid_size=16,
    )
    positions = [
        index for index, window in enumerate(data.windows)
        if data.episodes[window.episode_index].episode_index == args.episode_index
    ]
    if not positions:
        raise RuntimeError("contextual episode has no training windows")
    window = data.windows[positions[0]]
    episode = data.episodes[window.episode_index]
    start = episode.min_training_timestep
    if start < 1 or window.timestep != start:
        raise RuntimeError("training starts before expert continuation")
    sample = data[positions[0]]
    indices = np.array([0, start - 3, start - 2, start - 1, start])
    ee = np.load(episode.path / "ee_pose.npy")
    joints = np.load(episode.path / "qpos.npy")
    actions = np.load(episode.path / "actions.npy")
    expected_states = np.concatenate((ee[indices], joints[indices, 7:8]), axis=1)
    actual_states = sample["robot_state"].numpy()
    mean = np.asarray(data.normalizer.state_mean, np.float32)
    std = np.asarray(data.normalizer.state_std, np.float32)
    assert np.max(np.abs(actual_states * std + mean - expected_states)) < 1e-5
    actual_actions = data.normalizer.denormalize_actions(sample["future_actions"].numpy())
    assert np.max(np.abs(actual_actions - actions[start:start + 8])) < 1e-5
    assert sample["phase_labels"][0].item() == 0
    cache = np.load(
        f"{args.feature_cache_root}/reach_target/variation_{episode.variation}/"
        f"episode_{episode.episode_index:03d}.npy"
    )
    assert np.max(np.abs(sample["context_visual"].numpy() - cache[indices])) < 1e-3
    print(json.dumps({
        "episode_index": episode.episode_index,
        "first_training_timestep": start,
        "context_frame_indices": indices.tolist(),
        "expert_action_index": start,
        "verified_training_windows": len(positions),
        "first_action_xyz_m": actions[start, :3].tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
