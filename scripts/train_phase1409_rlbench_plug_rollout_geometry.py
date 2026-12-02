#!/usr/bin/env python3
"""Fine-tune the compact Plug spatial expert on train-only controller rollouts.

Simulator prong/hole geometry is training supervision only. Deployment remains
RGB-D plus observed end-effector pose, with the shared EI-WAM body frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import train_phase1293_plug_terminal_residual as terminal  # noqa: E402
import train_phase1356_rlbench_plug_spatial_geometry as spatial  # noqa: E402


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_rollouts(root: Path):
    keys = (
        "front", "wrist", "state", "front_uv", "wrist_uv", "geometry",
        "contact", "seed", "step",
    )
    values = {key: [] for key in keys}
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coordinates = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(np.float32)
    for path in sorted(root.glob("seed_*/step_*.npz")):
        with np.load(path, allow_pickle=False) as sample:
            required = {
                "front_rgb", "wrist_rgb", "front_point_cloud",
                "wrist_point_cloud", "ee_pose", "prong_positions",
                "hole_positions", "center_residual", "pair_rotation_vector",
                "detected", "episode_seed", "rollout_step",
            }
            if not required.issubset(sample.files):
                continue
            pose = np.asarray(sample["ee_pose"], np.float32)
            front_points = np.asarray(sample["front_point_cloud"], np.float32)
            wrist_points = np.asarray(sample["wrist_point_cloud"], np.float32)
            prongs = np.asarray(sample["prong_positions"], np.float32)
            holes = np.asarray(sample["hole_positions"], np.float32)
            front = terminal.view_tensor(
                sample["front_rgb"], front_points, pose, False
            )
            wrist = terminal.view_tensor(
                sample["wrist_rgb"], wrist_points, pose, True
            )
            values["front"].append(np.concatenate((front, coordinates), axis=0))
            values["wrist"].append(np.concatenate((wrist, coordinates), axis=0))
            values["state"].append(np.concatenate((
                (pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE,
                pose[3:7],
            )).astype(np.float32))
            targets = np.stack((holes.mean(0), prongs.mean(0)))
            values["front_uv"].append(np.stack([
                spatial.nearest_uv(front_points, target) for target in targets
            ]))
            values["wrist_uv"].append(np.stack([
                spatial.nearest_uv(wrist_points, target) for target in targets
            ]))
            values["geometry"].append(np.concatenate((
                np.asarray(sample["center_residual"], np.float32)
                / spatial.TRANSLATION_SCALE,
                np.asarray(sample["pair_rotation_vector"], np.float32)
                / spatial.ROTATION_SCALE,
            )))
            values["contact"].append(int(np.asarray(sample["detected"]).sum()))
            values["seed"].append(int(np.asarray(sample["episode_seed"])))
            values["step"].append(int(np.asarray(sample["rollout_step"])))
    if not values["geometry"]:
        raise RuntimeError(f"no geometry-labelled rollout samples under {root}")
    tensors = tuple(
        torch.from_numpy(np.stack(values[key]).astype(np.float32))
        for key in ("front", "wrist", "state", "front_uv", "wrist_uv", "geometry")
    )
    return tensors + (
        np.asarray(values["contact"], np.int64),
        np.asarray(values["seed"], np.int64),
        np.asarray(values["step"], np.int64),
    )


def build_model(checkpoint: Path) -> spatial.PlugSpatialGeometry:
    payload = torch.load(checkpoint, map_location="cpu")
    model = spatial.PlugSpatialGeometry()
    model.load_state_dict(payload["state_dict"])
    return model


def train_model(
    checkpoint: Path, data, mask: np.ndarray, steps: int, seed: int,
    contact_weights: tuple[float, float, float],
):
    set_deterministic(seed)
    model = build_model(checkpoint).cuda().train()
    anchor = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    front, wrist, state, front_uv, wrist_uv, geometry = data[:6]
    contact, seeds = data[6:8]
    ids_np = np.flatnonzero(mask)
    counts = {value: int(np.sum(seeds[ids_np] == value)) for value in np.unique(seeds[ids_np])}
    sampling = np.asarray([
        (1.0 / counts[int(seeds[index])])
        * contact_weights[min(int(contact[index]), 2)]
        for index in ids_np
    ], np.float64)
    sampling /= sampling.sum()
    generator = np.random.default_rng(seed)
    cuda_generator = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        chosen_np = generator.choice(ids_np, size=min(96, len(ids_np)), replace=True, p=sampling)
        chosen = torch.from_numpy(chosen_np).long()
        f = front[chosen].cuda(non_blocking=True)
        w = wrist[chosen].cuda(non_blocking=True)
        s = state[chosen].cuda(non_blocking=True)
        f_uv = front_uv[chosen].cuda(non_blocking=True)
        w_uv = wrist_uv[chosen].cuda(non_blocking=True)
        target = geometry[chosen].cuda(non_blocking=True)
        f_shift = torch.randint(-3, 4, (len(chosen), 2), generator=cuda_generator, device="cuda").float()
        w_shift = torch.randint(-3, 4, (len(chosen), 2), generator=cuda_generator, device="cuda").float()
        f, f_uv = spatial.transform_view(f, f_uv, f_shift)
        w, w_uv = spatial.transform_view(w, w_uv, w_shift)
        brightness = 0.9 + 0.2 * torch.rand(
            (len(chosen), 1, 1, 1), generator=cuda_generator, device="cuda"
        )
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        prediction, f_logits, w_logits = model(f, w, s)
        heatmap = -(
            spatial.target_distribution(f_uv) * torch.log_softmax(f_logits, 2)
        ).sum(2).mean() - (
            spatial.target_distribution(w_uv) * torch.log_softmax(w_logits, 2)
        ).sum(2).mean()
        localization = (
            ((spatial.expected_uv(f_logits) - f_uv) / 64.0).square().mean()
            + ((spatial.expected_uv(w_logits) - w_uv) / 64.0).square().mean()
        )
        center = F.smooth_l1_loss(
            prediction[:, :3], target[:, :3], beta=0.04
        )
        rotation = F.smooth_l1_loss(
            prediction[:, 3:], target[:, 3:], beta=0.04
        )
        anchor_loss = sum(
            (parameter - anchor[name]).square().mean()
            for name, parameter in model.named_parameters()
        )
        loss = heatmap + 10.0 * localization + 8.0 * center + rotation + 0.01 * anchor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, data, ids: np.ndarray):
    front, wrist, state = data[:3]
    outputs = []
    for start in range(0, len(ids), 128):
        chosen = torch.from_numpy(ids[start:start + 128]).long()
        output, _, _ = model(
            front[chosen].cuda(), wrist[chosen].cuda(), state[chosen].cuda()
        )
        outputs.append(output.cpu())
    return torch.cat(outputs).numpy()


def metrics(prediction: np.ndarray, target: np.ndarray, contact: np.ndarray) -> dict:
    error = np.linalg.norm(
        (prediction[:, :3] - target[:, :3]) * spatial.TRANSLATION_SCALE,
        axis=1,
    ) * 1000.0
    row = {
        "samples": int(len(error)),
        "center_mean_mm": float(error.mean()),
        "center_median_mm": float(np.median(error)),
        "center_p90_mm": float(np.percentile(error, 90)),
    }
    for value, name in ((0, "no_contact"), (1, "one_contact"), (2, "both_contact")):
        keep = contact == value
        row[f"{name}_samples"] = int(keep.sum())
        row[f"{name}_center_mean_mm"] = float(error[keep].mean()) if keep.any() else None
        row[f"{name}_center_p90_mm"] = float(np.percentile(error[keep], 90)) if keep.any() else None
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--contact-weights", type=float, nargs=3, default=(1.0, 3.0, 3.0))
    args = parser.parse_args()
    if any(weight <= 0 for weight in args.contact_weights):
        raise ValueError("contact sampling weights must all be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_rollouts(args.rollout_root)
    contact, seeds = data[6:8]
    target = data[5].numpy()
    unique_seeds = np.unique(seeds)
    if int(unique_seeds.min()) < 730000 or int(unique_seeds.max()) > 730063:
        raise ValueError("Plug expert training is restricted to optimization seeds 730000-730063")
    baseline_model = build_model(args.base_checkpoint).cuda().eval()
    baseline_prediction = predict(baseline_model, data, np.arange(len(seeds)))
    baseline = metrics(baseline_prediction, target, contact)
    folds = []
    oof = np.zeros_like(target)
    for fold in range(4):
        validation = np.isin(seeds, unique_seeds[unique_seeds % 4 == fold])
        model = train_model(
            args.base_checkpoint, data, ~validation, args.steps,
            20261409 + fold, tuple(args.contact_weights),
        )
        ids = np.flatnonzero(validation)
        prediction = predict(model, data, ids)
        oof[ids] = prediction
        row = metrics(prediction, target[ids], contact[ids])
        row.update({
            "fold": fold,
            "validation_seeds": np.unique(seeds[ids]).tolist(),
        })
        folds.append(row)
        print(json.dumps(row), flush=True)
    full = train_model(
        args.base_checkpoint, data, np.ones(len(seeds), bool), args.steps,
        20261417, tuple(args.contact_weights),
    )
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-spatial-geometry.v1",
        "state_dict": full.cpu().state_dict(),
        "translation_scale": float(spatial.TRANSLATION_SCALE),
        "rotation_scale": float(spatial.ROTATION_SCALE),
        "parameter_count": sum(parameter.numel() for parameter in full.parameters()),
        "training_episode_indices": [
            int(unique_seeds.min() - 730000),
            int(unique_seeds.max() - 730000),
        ],
        "rollout_seed_range": [int(unique_seeds.min()), int(unique_seeds.max())],
        "contact_sampling_weights": list(args.contact_weights),
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "training_only_privileged_labels": ["two_prong_positions", "two_hole_positions"],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_spatial_geometry.pt")
    np.savez_compressed(
        args.out / "oof_predictions.npz",
        seeds=seeds,
        contact=contact,
        prediction=oof,
        target=target,
        baseline_prediction=baseline_prediction,
    )
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-rollout-geometry-cv.v1",
        "rollout_root": str(args.rollout_root),
        "base_checkpoint": str(args.base_checkpoint),
        "samples": int(len(seeds)),
        "rollout_seeds": unique_seeds.tolist(),
        "contact_class_counts_0_1_2": [int(np.sum(contact == value)) for value in range(3)],
        "baseline": baseline,
        "folds": folds,
        "oof": metrics(oof, target, contact),
        "parameter_count": checkpoint["parameter_count"],
        "contact_sampling_weights": list(args.contact_weights),
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
