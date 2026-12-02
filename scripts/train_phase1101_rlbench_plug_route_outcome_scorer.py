#!/usr/bin/env python3
"""Fit a tiny PlugCharger route-success scorer from selection-only outcomes.

The 53M EI-WAM body and its 0--63 route bank stay frozen.  Only terminal
success labels from protocol selection seeds 64--71 supervise this head;
episodes 72--79 remain untouched for the closed-loop gate.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sparseroute_wam.models.rlbench_trajectory_route import initial_scene_feature


SELECTED = re.compile(
    r"selected train-only episodic route task=plug_charger_in_power_supply "
    r"episode=episode(?P<episode>\d+)\.npz rgb_cos=(?P<distance>[0-9.eE+-]+)"
)
TARGET_INDEX = re.compile(r"target_index=(?P<index>\d+)")


def quat_angle(left: np.ndarray, right: np.ndarray) -> float:
    left = left / max(float(np.linalg.norm(left)), 1e-8)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    return float(2.0 * np.arccos(np.clip(abs(float(left @ right)), 0.0, 1.0)))


def path_length(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())


def route_geometry(path: Path) -> np.ndarray:
    with np.load(path) as episode:
        pose = np.asarray(episode["ee_pose"], np.float32)
        gripper = np.asarray(episode["gripper"], np.float32).reshape(-1)
    length = min(len(pose), len(gripper))
    pose, gripper = pose[:length], gripper[:length]
    close = np.flatnonzero((gripper[:-1] >= 0.5) & (gripper[1:] < 0.5)) + 1
    contact = int(close[0]) if close.size else max(0, length // 2)
    xyz = pose[:, :3]
    start, grasp, end = xyz[0], xyz[contact], xyz[-1]
    pre = grasp - start
    post = end - grasp
    pre_length = path_length(xyz[: contact + 1])
    post_length = path_length(xyz[contact:])
    return np.asarray([
        length / 200.0,
        contact / max(1, length - 1),
        *start,
        *grasp,
        *end,
        *pre,
        *post,
        pre_length,
        post_length,
        float(np.linalg.norm(pre)) / max(pre_length, 1e-5),
        float(np.linalg.norm(post)) / max(post_length, 1e-5),
        quat_angle(pose[0, 3:7], pose[contact, 3:7]),
        quat_angle(pose[contact, 3:7], pose[-1, 3:7]),
        float(np.count_nonzero(np.diff(gripper >= 0.5))),
    ], np.float32)


def load_route_bank(root: Path, pca_dim: int) -> tuple[dict[int, np.ndarray], dict]:
    rows = []
    geometry = {}
    paths = {}
    route_lengths = {}
    for path in sorted(
        (root / "plug_charger_in_power_supply").glob("variation*/episode*.npz")
    ):
        match = re.search(r"episode(\d+)\.npz$", path.name)
        if match is None or int(match.group(1)) > 63:
            continue
        episode = int(match.group(1))
        with np.load(path) as data:
            visual = initial_scene_feature(
                data["front_rgb"][0], data["wrist_rgb"][0], 16
            )
            route_length = int(len(np.asarray(data["ee_pose"])))
        rows.append((episode, visual))
        geometry[episode] = route_geometry(path)
        route_lengths[episode] = route_length
        paths[episode] = str(path)
    episodes = [row[0] for row in rows]
    visual = np.stack([row[1] for row in rows]).astype(np.float32)
    visual_mean = visual.mean(axis=0)
    _, _, vh = np.linalg.svd(visual - visual_mean, full_matrices=False)
    components = vh[:pca_dim].astype(np.float32)
    projected = (visual - visual_mean) @ components.T
    bank = {
        episode: np.concatenate([projected[index], geometry[episode]])
        for index, episode in enumerate(episodes)
    }
    return bank, {
        "visual_mean": visual_mean,
        "visual_components": components,
        "route_paths": paths,
        "route_lengths": route_lengths,
    }


def load_rows(
    results: Path, bank: dict[int, np.ndarray], route_lengths: dict[int, int]
) -> list[dict]:
    rows = []
    for rank_dir in sorted(results.glob("rank*")):
        if not (rank_dir / "summary.json").is_file():
            continue
        rank = int(rank_dir.name[len("rank"):])
        for result_path in sorted(rank_dir.glob("closed_loop_gate/*/*.json")):
            result = json.loads(result_path.read_text())
            rollout = result["rollouts"][0]
            seed = int(rollout["seed"])
            logs = list((rank_dir / "policy_logs").glob(f"*seed{seed}.log"))
            if len(logs) != 1:
                raise RuntimeError(f"expected one policy log for rank={rank}, seed={seed}")
            selected = SELECTED.search(logs[0].read_text())
            if selected is None:
                raise RuntimeError(f"selected route absent from {logs[0]}")
            episode = int(selected.group("episode"))
            distance = float(selected.group("distance"))
            target_indices = [
                int(match.group("index"))
                for match in TARGET_INDEX.finditer(logs[0].read_text())
            ]
            max_progress = max(target_indices, default=0) / max(
                1, route_lengths[episode] - 1
            )
            success = bool(rollout["success"])
            outcome_quality = 1.0 if success else float(np.clip(max_progress, 0.0, 0.97))
            if episode not in bank:
                raise RuntimeError(f"route episode {episode} is outside strict 0--63 bank")
            feature = np.concatenate([
                np.asarray([distance, rank / 5.0], np.float32), bank[episode]
            ])
            rows.append({
                "seed": seed,
                "rank": rank,
                "route_episode": episode,
                "retrieval_distance": distance,
                "success": success,
                "max_route_progress": max_progress,
                "outcome_quality": outcome_quality,
                "feature": feature,
                "result": str(result_path),
                "policy_log": str(logs[0]),
            })
    return rows


def fit_linear(
    x: np.ndarray, y: np.ndarray, weight_decay: float, seed: int,
    steps: int = 1800,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    values = torch.from_numpy(x).float()
    target = torch.from_numpy(y).float().clamp(0.01, 0.99)
    target_logit = torch.logit(target)
    weight = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=0.025, weight_decay=weight_decay)
    for _ in range(steps):
        loss = F.smooth_l1_loss(values @ weight + bias, target_logit)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return weight.detach().numpy(), float(bias.detach())


def grouped_cv(x: np.ndarray, y: np.ndarray, seeds: np.ndarray, decay: float) -> dict:
    predictions = np.zeros(len(y), np.float32)
    for fold, held_seed in enumerate(sorted(set(int(v) for v in seeds))):
        train = seeds != held_seed
        held = ~train
        mean = x[train].mean(axis=0)
        std = x[train].std(axis=0).clip(1e-4)
        weight, bias = fit_linear(
            (x[train] - mean) / std, y[train], decay, 20260941 + fold
        )
        predictions[held] = (x[held] - mean) / std @ weight + bias
    probability = 1.0 / (1.0 + np.exp(-np.clip(predictions, -20, 20)))
    by_alpha = {}
    for alpha in (0.0, 0.10, 0.25, 0.50, 0.75, 1.0):
        selected_successes = 0
        selected_quality = []
        baseline_quality = []
        choices = {}
        for seed in sorted(set(int(v) for v in seeds)):
            indices = np.flatnonzero(seeds == seed)
            score = (
                (1.0 - alpha) * (-DISTANCE_CACHE[indices])
                + alpha * probability[indices]
            )
            chosen = int(indices[np.argmax(score)])
            baseline = int(indices[np.argmin(DISTANCE_CACHE[indices])])
            selected_successes += int(SUCCESS_CACHE[chosen])
            selected_quality.append(float(y[chosen]))
            baseline_quality.append(float(y[baseline]))
            choices[str(seed)] = {
                "selected_rank": int(RANK_CACHE[chosen]),
                "selected_route_episode": int(EPISODE_CACHE[chosen]),
                "selected_success": bool(SUCCESS_CACHE[chosen]),
                "selected_quality": float(y[chosen]),
            }
        by_alpha[f"{alpha:.2f}"] = {
            "top1_successes": selected_successes,
            "top1_trials": len(set(int(v) for v in seeds)),
            "mean_selected_quality": float(np.mean(selected_quality)),
            "mean_baseline_quality": float(np.mean(baseline_quality)),
            "choices": choices,
        }
    selected_alpha = min(
        by_alpha,
        key=lambda key: (
            -by_alpha[key]["top1_successes"],
            -by_alpha[key]["mean_selected_quality"],
            float(key),
        ),
    )
    return {
        "weight_decay": decay,
        "selected_blend_alpha": float(selected_alpha),
        "top1_successes": by_alpha[selected_alpha]["top1_successes"],
        "top1_trials": by_alpha[selected_alpha]["top1_trials"],
        "baseline_successes": by_alpha["0.00"]["top1_successes"],
        "mean_selected_quality": by_alpha[selected_alpha]["mean_selected_quality"],
        "mean_baseline_quality": by_alpha["0.00"]["mean_selected_quality"],
        "brier": float(np.mean((probability - y) ** 2)),
        "choices": by_alpha[selected_alpha]["choices"],
        "by_alpha": by_alpha,
    }


RANK_CACHE: np.ndarray
DISTANCE_CACHE: np.ndarray
EPISODE_CACHE: np.ndarray
SUCCESS_CACHE: np.ndarray


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pca-dim", type=int, default=8)
    parser.add_argument("--min-examples", type=int, default=24)
    args = parser.parse_args()
    bank, pca = load_route_bank(args.trajectory_root, args.pca_dim)
    rows = load_rows(args.results, bank, pca["route_lengths"])
    if len(rows) < args.min_examples:
        raise RuntimeError(f"route outcome collection incomplete: only {len(rows)} rows")
    x = np.stack([row.pop("feature") for row in rows]).astype(np.float32)
    y = np.asarray([row["outcome_quality"] for row in rows], np.float32)
    seeds = np.asarray([row["seed"] for row in rows], np.int64)
    global RANK_CACHE, DISTANCE_CACHE, EPISODE_CACHE, SUCCESS_CACHE
    RANK_CACHE = np.asarray([row["rank"] for row in rows], np.int64)
    DISTANCE_CACHE = np.asarray(
        [row["retrieval_distance"] for row in rows], np.float32
    )
    EPISODE_CACHE = np.asarray([row["route_episode"] for row in rows], np.int64)
    SUCCESS_CACHE = np.asarray([row["success"] for row in rows], bool)
    candidates = [grouped_cv(x, y, seeds, decay) for decay in (1e-3, 1e-2, 0.1, 1.0)]
    selected = min(
        candidates,
        key=lambda row: (
            -row["top1_successes"],
            -row["mean_selected_quality"],
            row["brier"],
            row["weight_decay"],
        ),
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0).clip(1e-4)
    weight, bias = fit_linear(
        (x - mean) / std, y, selected["weight_decay"], 20260950
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-selection-route-outcome-linear.v1",
        "task": "plug_charger_in_power_supply",
        "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std),
        "weight": torch.from_numpy(weight),
        "bias": bias,
        "selected_blend_alpha": selected["selected_blend_alpha"],
        "grid_size": 16,
        "visual_mean": torch.from_numpy(pca["visual_mean"]),
        "visual_components": torch.from_numpy(pca["visual_components"]),
        "parameter_count": int(weight.size + 1),
        "contract": {
            "optimization_route_episode_indices": [0, 63],
            "closed_loop_selection_episode_indices": [64, 71],
            "closed_loop_gate_episode_indices": [72, 79],
            "official_validation_used": False,
            "sealed_test_used": False,
            "policy_privileged_state_used": False,
            "shared_53m_body_frozen": True,
            "selection_target": (
                "terminal success, then maximum policy-visible route progress"
            ),
        },
        "selection": {"candidates": candidates, "selected": selected},
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = {key: value for key, value in payload.items() if not torch.is_tensor(value)}
    summary["feature_dim"] = int(x.shape[1])
    summary["examples"] = int(len(rows))
    summary["positive_examples"] = int(SUCCESS_CACHE.sum())
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
