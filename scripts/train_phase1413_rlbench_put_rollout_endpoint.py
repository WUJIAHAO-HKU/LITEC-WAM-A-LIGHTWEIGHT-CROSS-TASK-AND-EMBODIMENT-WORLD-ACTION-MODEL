#!/usr/bin/env python3
"""Train a tiny PutUmbrella endpoint-and-phase expert on train rollouts.

Simulator object geometry is used only to create optimization labels. Runtime
inputs remain dual-view RGB-D, observed end-effector pose, and gripper command.
Validation folds are grouped by rollout seed to prevent adjacent-frame leakage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import train_phase1293_plug_terminal_residual as terminal  # noqa: E402
import train_phase1356_rlbench_plug_spatial_geometry as spatial  # noqa: E402


RESIDUAL_SCALE = np.asarray([0.30, 0.30, 0.40], np.float32)


class PutEndpointExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = spatial.SpatialKeypointEncoder()
        self.wrist = spatial.SpatialKeypointEncoder()
        self.head = nn.Sequential(
            nn.Linear(2 * 2 * 24 + 8, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )

    def forward(self, front, wrist, state):
        front_logits, front_feature = self.front(front)
        wrist_logits, wrist_feature = self.wrist(wrist)
        output = self.head(torch.cat((front_feature, wrist_feature, state), 1))
        return output[:, :3], output[:, 3:], front_logits, wrist_logits


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_rollouts(roots: list[Path]):
    names = (
        "front", "wrist", "state", "front_uv", "wrist_uv", "residual",
        "phase", "seed", "step",
    )
    values = {name: [] for name in names}
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coordinates = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(
        np.float32
    )
    required = {
        "front_rgb", "wrist_rgb", "front_point_cloud", "wrist_point_cloud",
        "ee_pose", "gripper_command", "closest_surface_point", "sensor_position",
        "surface_to_sensor_residual", "grasped", "detected", "episode_seed",
        "rollout_step",
    }
    paths = sorted(path for root in roots for path in root.glob("seed_*/step_*.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            if not required.issubset(sample.files):
                continue
            pose = np.asarray(sample["ee_pose"], np.float32)
            front_points = np.asarray(sample["front_point_cloud"], np.float32)
            wrist_points = np.asarray(sample["wrist_point_cloud"], np.float32)
            residual = np.asarray(
                sample["surface_to_sensor_residual"], np.float32
            )
            if (
                not np.all(np.isfinite(residual))
                or float(np.linalg.norm(residual)) > 1.0
            ):
                # A small number of failed physics rollouts can eject the
                # object far outside the reachable workspace. They are valid
                # controller failures but not meaningful visual-geometry
                # regression targets.
                continue
            front = terminal.view_tensor(
                sample["front_rgb"], front_points, pose, False
            )
            wrist = terminal.view_tensor(
                sample["wrist_rgb"], wrist_points, pose, True
            )
            values["front"].append(np.concatenate((front, coordinates), 0))
            values["wrist"].append(np.concatenate((wrist, coordinates), 0))
            gripper = float(np.asarray(sample["gripper_command"]))
            values["state"].append(np.concatenate((
                (pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE,
                pose[3:7],
                np.asarray([gripper], np.float32),
            )).astype(np.float32))
            targets = np.stack((
                np.asarray(sample["sensor_position"], np.float32),
                np.asarray(sample["closest_surface_point"], np.float32),
            ))
            values["front_uv"].append(np.stack([
                spatial.nearest_uv(front_points, target) for target in targets
            ]))
            values["wrist_uv"].append(np.stack([
                spatial.nearest_uv(wrist_points, target) for target in targets
            ]))
            values["residual"].append(residual / RESIDUAL_SCALE)
            # The proximity sensor detects the object within a finite volume;
            # its origin lies below the stand opening. A 10 cm surface-radius
            # label therefore matches the physical pre-release manifold much
            # better than forcing the surface to the sensor origin.
            near = float(np.linalg.norm(residual) <= 0.10)
            values["phase"].append(np.asarray([
                float(bool(sample["grasped"])), near,
                float(bool(sample["detected"])),
            ], np.float32))
            values["seed"].append(int(sample["episode_seed"]))
            values["step"].append(int(sample["rollout_step"]))
    if not values["residual"]:
        raise RuntimeError(f"no valid Put rollout samples under {roots}")
    tensors = tuple(
        torch.from_numpy(np.stack(values[name]).astype(np.float32))
        for name in (
            "front", "wrist", "state", "front_uv", "wrist_uv", "residual",
            "phase",
        )
    )
    return tensors + (
        np.asarray(values["seed"], np.int64),
        np.asarray(values["step"], np.int64),
    )


def train_model(
    data, mask: np.ndarray, steps: int, seed: int,
    detected_pos_weight: float, geometry_loss_weight: float,
):
    set_deterministic(seed)
    model = PutEndpointExpert().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    front, wrist, state, front_uv, wrist_uv, residual, phase = data[:7]
    seeds = data[7]
    ids = np.flatnonzero(mask)
    counts = {
        value: int(np.sum(seeds[ids] == value)) for value in np.unique(seeds[ids])
    }
    phase_np = phase.numpy()
    sample_weight = np.asarray([
        (1.0 / counts[int(seeds[index])])
        * (1.0 + 1.5 * phase_np[index, 0] + 3.0 * phase_np[index, 1])
        for index in ids
    ], np.float64)
    sample_weight /= sample_weight.sum()
    positives = phase_np[ids].sum(0)
    negatives = len(ids) - positives
    positive_weight = torch.from_numpy(
        np.clip(negatives / np.maximum(positives, 1.0), 1.0, 20.0)
        .astype(np.float32)
    ).cuda()
    positive_weight[2] = float(detected_pos_weight)
    generator = np.random.default_rng(seed)
    cuda_generator = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        chosen_np = generator.choice(
            ids, size=min(96, len(ids)), replace=True, p=sample_weight
        )
        chosen = torch.from_numpy(chosen_np).long()
        f = front[chosen].cuda(non_blocking=True)
        w = wrist[chosen].cuda(non_blocking=True)
        s = state[chosen].cuda(non_blocking=True)
        f_uv = front_uv[chosen].cuda(non_blocking=True)
        w_uv = wrist_uv[chosen].cuda(non_blocking=True)
        residual_target = residual[chosen].cuda(non_blocking=True)
        phase_target = phase[chosen].cuda(non_blocking=True)
        f_shift = torch.randint(
            -3, 4, (len(chosen), 2), generator=cuda_generator, device="cuda"
        ).float()
        w_shift = torch.randint(
            -3, 4, (len(chosen), 2), generator=cuda_generator, device="cuda"
        ).float()
        f, f_uv = spatial.transform_view(f, f_uv, f_shift)
        w, w_uv = spatial.transform_view(w, w_uv, w_shift)
        brightness = 0.9 + 0.2 * torch.rand(
            (len(chosen), 1, 1, 1), generator=cuda_generator, device="cuda"
        )
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        residual_prediction, phase_logits, f_logits, w_logits = model(f, w, s)
        heatmap = -(
            spatial.target_distribution(f_uv) * torch.log_softmax(f_logits, 2)
        ).sum(2).mean() - (
            spatial.target_distribution(w_uv) * torch.log_softmax(w_logits, 2)
        ).sum(2).mean()
        localization = (
            ((spatial.expected_uv(f_logits) - f_uv) / 64.0).square().mean()
            + ((spatial.expected_uv(w_logits) - w_uv) / 64.0).square().mean()
        )
        geometry_weight = 1.0 + 1.5 * phase_target[:, 0] + 3.0 * phase_target[:, 1]
        geometry = F.smooth_l1_loss(
            residual_prediction, residual_target, beta=0.04, reduction="none"
        ).mean(1)
        phase_loss = F.binary_cross_entropy_with_logits(
            phase_logits, phase_target, pos_weight=positive_weight
        )
        loss = (
            heatmap + 8.0 * localization
            + float(geometry_loss_weight) * (geometry * geometry_weight).mean()
            + 1.5 * phase_loss
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, data, ids: np.ndarray):
    outputs, phases = [], []
    for start in range(0, len(ids), 128):
        chosen = torch.from_numpy(ids[start:start + 128]).long()
        residual, phase, _, _ = model(
            data[0][chosen].cuda(), data[1][chosen].cuda(),
            data[2][chosen].cuda(),
        )
        outputs.append(residual.cpu())
        phases.append(torch.sigmoid(phase).cpu())
    return torch.cat(outputs).numpy(), torch.cat(phases).numpy()


def binary_metrics(score: np.ndarray, target: np.ndarray) -> dict:
    prediction = score >= 0.5
    target = target.astype(bool)
    tp = int(np.sum(prediction & target))
    tn = int(np.sum(~prediction & ~target))
    fp = int(np.sum(prediction & ~target))
    fn = int(np.sum(~prediction & target))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {
        "positives": int(target.sum()), "tp": tp, "tn": tn, "fp": fp,
        "fn": fn, "balanced_accuracy": float((tpr + tnr) / 2.0),
    }


def metrics(residual_prediction, phase_score, residual_target, phase_target):
    error = np.linalg.norm(
        (residual_prediction - residual_target) * RESIDUAL_SCALE, axis=1
    ) * 1000.0
    result = {
        "samples": int(len(error)),
        "residual_mean_mm": float(error.mean()),
        "residual_median_mm": float(np.median(error)),
        "residual_p90_mm": float(np.percentile(error, 90)),
    }
    for index, name in enumerate(("grasped", "near", "detected")):
        keep = phase_target[:, index] > 0.5
        result[f"{name}_residual_mean_mm"] = (
            float(error[keep].mean()) if keep.any() else None
        )
        result[f"{name}_classification"] = binary_metrics(
            phase_score[:, index], phase_target[:, index]
        )
    return result


def stratified_seed_folds(seeds: np.ndarray, detected: np.ndarray) -> list[np.ndarray]:
    """Balance rare detected events across grouped CV folds without frame leakage."""
    groups = []
    for seed in np.unique(seeds):
        mask = seeds == seed
        groups.append((int(seed), int(np.sum(detected[mask] > 0.5)), int(mask.sum())))
    positive = sorted((row for row in groups if row[1]), key=lambda row: (-row[1], row[0]))
    negative = sorted((row for row in groups if not row[1]), key=lambda row: (-row[2], row[0]))
    buckets = [[] for _ in range(4)]
    positive_counts = [0] * 4
    sample_counts = [0] * 4
    for seed, positives, samples in positive + negative:
        if positives:
            fold = min(range(4), key=lambda i: (
                len([item for item in buckets[i] if item[1] > 0]),
                positive_counts[i], sample_counts[i], i,
            ))
        else:
            fold = min(range(4), key=lambda i: (sample_counts[i], len(buckets[i]), i))
        buckets[fold].append((seed, positives, samples))
        positive_counts[fold] += positives
        sample_counts[fold] += samples
    return [np.asarray([item[0] for item in bucket], np.int64) for bucket in buckets]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--detected-pos-weight", type=float, default=20.0)
    parser.add_argument("--geometry-loss-weight", type=float, default=6.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_rollouts(args.rollout_root)
    seeds = data[7]
    residual_target = data[5].numpy()
    phase_target = data[6].numpy()
    unique_seeds = np.unique(seeds)
    if int(unique_seeds.min()) < 730000 or int(unique_seeds.max()) > 730063:
        raise ValueError("Put expert training is restricted to optimization seeds 730000-730063")
    zero_prediction = np.zeros_like(residual_target)
    zero_phase = np.zeros_like(phase_target)
    baseline = metrics(
        zero_prediction, zero_phase, residual_target, phase_target
    )
    oof_residual = np.zeros_like(residual_target)
    oof_phase = np.zeros_like(phase_target)
    folds = []
    fold_seeds = stratified_seed_folds(seeds, phase_target[:, 2])
    for fold, validation_seeds in enumerate(fold_seeds):
        validation = np.isin(seeds, validation_seeds)
        model = train_model(
            data, ~validation, args.steps, 20261413 + fold,
            args.detected_pos_weight, args.geometry_loss_weight,
        )
        ids = np.flatnonzero(validation)
        residual, phase = predict(model, data, ids)
        oof_residual[ids] = residual
        oof_phase[ids] = phase
        row = metrics(
            residual, phase, residual_target[ids], phase_target[ids]
        )
        row.update({
            "fold": fold,
            "validation_seeds": np.unique(seeds[ids]).tolist(),
        })
        folds.append(row)
        print(json.dumps(row), flush=True)
    full = train_model(
        data, np.ones(len(seeds), bool), args.steps, 20261421,
        args.detected_pos_weight, args.geometry_loss_weight,
    )
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-put-endpoint-expert.v1",
        "state_dict": full.cpu().state_dict(),
        "residual_scale": RESIDUAL_SCALE.tolist(),
        "parameter_count": sum(p.numel() for p in full.parameters()),
        "detected_pos_weight": args.detected_pos_weight,
        "geometry_loss_weight": args.geometry_loss_weight,
        "training_episode_indices": [
            int(unique_seeds.min() - 730000),
            int(unique_seeds.max() - 730000),
        ],
        "rollout_seed_range": [int(unique_seeds.min()), int(unique_seeds.max())],
        "runtime_inputs": [
            "front_rgbd", "wrist_rgbd", "ee_pose", "gripper_command"
        ],
        "training_only_privileged_labels": [
            "umbrella_mesh_surface", "success_sensor_position",
            "grasped", "detected",
        ],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "put_endpoint_expert.pt")
    np.savez_compressed(
        args.out / "oof_predictions.npz",
        seeds=seeds,
        steps=data[8],
        residual_prediction=oof_residual,
        residual_target=residual_target,
        phase_probability=oof_phase,
        phase_target=phase_target,
    )
    oof = metrics(
        oof_residual, oof_phase, residual_target, phase_target
    )
    summary = {
        "schema": "sparseroute-wam.rlbench-put-rollout-endpoint-cv.v1",
        "rollout_roots": [str(root) for root in args.rollout_root],
        "samples": int(len(seeds)),
        "rollout_seeds": unique_seeds.tolist(),
        "phase_positive_counts_grasped_near_detected": (
            phase_target.sum(0).astype(int).tolist()
        ),
        "zero_residual_baseline": baseline,
        "folds": folds,
        "fold_assignment": "detected-event-stratified grouped by train rollout seed",
        "oof": oof,
        "parameter_count": checkpoint["parameter_count"],
        "detected_pos_weight": args.detected_pos_weight,
        "geometry_loss_weight": args.geometry_loss_weight,
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
