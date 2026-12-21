#!/usr/bin/env python3
"""Fine-tune a compact release gate on train-only closed-loop trajectories.

The target is predictive: both prong contacts must remain active for the current
frame and the next two environment frames.  Simulator contacts are used only
to construct optimization labels; deployment inputs remain front/wrist RGB-D
and observed end-effector pose.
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
import train_phase1313_rlbench_plug_contact_acquisition as acquisition  # noqa: E402


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_rollouts(roots: list[Path], horizon: int):
    values = {key: [] for key in (
        "front", "wrist", "state", "target", "current", "seed", "step"
    )}
    seed_dirs = []
    for root in roots:
        seed_dirs.extend(sorted(root.glob("seed_*")))
    for seed_dir in seed_dirs:
        paths = sorted(seed_dir.glob("step_*.npz"))
        rows = []
        for path in paths:
            with np.load(path, allow_pickle=False) as sample:
                rows.append({
                    "front_rgb": np.asarray(sample["front_rgb"], np.uint8),
                    "wrist_rgb": np.asarray(sample["wrist_rgb"], np.uint8),
                    "front_points": np.asarray(
                        sample["front_point_cloud"], np.float32
                    ),
                    "wrist_points": np.asarray(
                        sample["wrist_point_cloud"], np.float32
                    ),
                    "pose": np.asarray(sample["ee_pose"], np.float32),
                    "detected": np.asarray(sample["detected"], np.float32),
                    "seed": int(np.asarray(sample["episode_seed"])),
                    "step": int(np.asarray(sample["rollout_step"])),
                })
        for index in range(0, len(rows) - horizon + 1):
            window = rows[index : index + horizon]
            if any(
                window[offset]["step"] != window[0]["step"] + offset
                for offset in range(horizon)
            ):
                continue
            row = window[0]
            target = np.logical_and.reduce([
                item["detected"].astype(bool) for item in window
            ]).astype(np.float32)
            pose = row["pose"]
            values["front"].append(terminal.view_tensor(
                row["front_rgb"], row["front_points"], pose, False
            ))
            values["wrist"].append(terminal.view_tensor(
                row["wrist_rgb"], row["wrist_points"], pose, True
            ))
            values["state"].append(np.concatenate((
                (pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE,
                pose[3:7],
            )).astype(np.float32))
            values["target"].append(target)
            values["current"].append(row["detected"])
            values["seed"].append(row["seed"])
            values["step"].append(row["step"])
    if not values["target"]:
        raise RuntimeError(f"no contiguous rollout windows under {roots}")
    tensors = tuple(
        torch.from_numpy(np.stack(values[key]).astype(np.float32))
        for key in ("front", "wrist", "state", "target", "current")
    )
    return tensors + (
        np.asarray(values["seed"], np.int64),
        np.asarray(values["step"], np.int64),
    )


def build_model(base: Path) -> torch.nn.Module:
    payload = torch.load(base, map_location="cpu")
    model = acquisition.PlugContactServo()
    model.load_state_dict(payload["state_dict"])
    return model


def train_model(
    base: Path, data, mask: np.ndarray, steps: int, seed: int,
    train_scope: str = "all",
):
    set_deterministic(seed)
    model = build_model(base).cuda()
    if train_scope == "detect":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.detect.parameters():
            parameter.requires_grad_(True)
        # Preserve the rollout-invariant representation and disable trunk
        # dropout; only the 128->2 terminal event head is adapted.
        model.eval()
        model.detect.train()
        learning_rate = 3e-4
    else:
        model.train()
        learning_rate = 8e-5
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=learning_rate, weight_decay=3e-4
    )
    front, wrist, state, target, current = data
    ids = torch.from_numpy(np.flatnonzero(mask)).long()
    stable_both = target[ids].sum(1) == 2
    transient_both = (current[ids].sum(1) == 2) & ~stable_both
    sampling = torch.where(
        stable_both,
        torch.full_like(stable_both, 5.0, dtype=torch.float32),
        torch.where(
            transient_both,
            torch.full_like(stable_both, 6.0, dtype=torch.float32),
            torch.ones_like(stable_both, dtype=torch.float32),
        ),
    )
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        selected = ids[torch.multinomial(
            sampling, min(128, len(ids)), True, generator=generator
        )]
        f = front[selected].cuda(non_blocking=True).clone()
        w = wrist[selected].cuda(non_blocking=True).clone()
        s = state[selected].cuda(non_blocking=True)
        y = target[selected].cuda(non_blocking=True)
        brightness = (
            0.94 + 0.12 * torch.rand(
                (len(selected), 1, 1, 1), generator=generator
            )
        ).cuda()
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        _, _, logits = model(f, w, s)
        per_sensor = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        ).mean(1)
        batch_stable = y.sum(1) == 2
        batch_current = current[selected].cuda(non_blocking=True).sum(1) == 2
        weights = torch.where(
            batch_stable,
            torch.full_like(per_sensor, 2.5),
            torch.where(
                batch_current,
                torch.full_like(per_sensor, 3.5),
                torch.ones_like(per_sensor),
            ),
        )
        loss = (per_sensor * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, data, ids: np.ndarray) -> np.ndarray:
    front, wrist, state, _, _ = data
    outputs = []
    for start in range(0, len(ids), 256):
        selected = torch.from_numpy(ids[start : start + 256]).long()
        _, _, logits = model(
            front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()
        )
        outputs.append(torch.sigmoid(logits).cpu())
    return torch.cat(outputs).numpy()


def metrics(probability, target, current, threshold: float) -> dict[str, float]:
    predicted = (probability >= threshold).all(1)
    stable = target.sum(1) == 2
    current_count = current.sum(1)
    negative = ~stable
    recalls = []
    for label in (False, True):
        mask = stable == label
        if mask.any():
            recalls.append(float(np.mean(predicted[mask] == label)))
    transient = (current_count == 2) & negative
    one = current_count == 1
    none = current_count == 0
    return {
        "threshold": float(threshold),
        "balanced_accuracy": float(np.mean(recalls)),
        "stable_recall": float(np.mean(predicted[stable])) if stable.any() else 0.0,
        "false_positive_rate": (
            float(np.mean(predicted[negative])) if negative.any() else 0.0
        ),
        "transient_both_false_positive_rate": (
            float(np.mean(predicted[transient])) if transient.any() else 0.0
        ),
        "one_contact_false_positive_rate": (
            float(np.mean(predicted[one])) if one.any() else 0.0
        ),
        "no_contact_false_positive_rate": (
            float(np.mean(predicted[none])) if none.any() else 0.0
        ),
        "detections": int(predicted.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True, nargs="+")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--train-scope", choices=("all", "detect"), default="all"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    front, wrist, state, target, current, seeds, rollout_steps = load_rollouts(
        args.rollout_root, args.horizon
    )
    data = (front, wrist, state, target, current)
    unique_seeds = np.unique(seeds)
    oof = np.zeros((len(seeds), 2), np.float32)
    folds = []
    thresholds = (0.50, 0.65, 0.75, 0.85, 0.90, 0.95)
    for fold in range(4):
        validation_seed_mask = unique_seeds % 4 == fold
        validation_seeds = unique_seeds[validation_seed_mask]
        validation = np.isin(seeds, validation_seeds)
        training = ~validation
        if not training.any() or not validation.any():
            continue
        model = train_model(
            args.base_checkpoint, data, training, args.steps, 20261399 + fold,
            args.train_scope,
        )
        ids = np.flatnonzero(validation)
        probability = predict(model, data, ids)
        oof[ids] = probability
        row = {
            "fold": fold,
            "validation_seeds": validation_seeds.tolist(),
            "samples": int(len(ids)),
            "threshold_metrics": [
                metrics(
                    probability,
                    target[ids].numpy().astype(bool),
                    current[ids].numpy().astype(bool),
                    threshold,
                )
                for threshold in thresholds
            ],
        }
        folds.append(row)
        print(json.dumps(row), flush=True)
    oof_metrics = [
        metrics(
            oof,
            target.numpy().astype(bool),
            current.numpy().astype(bool),
            threshold,
        )
        for threshold in thresholds
    ]
    # Choose on train-only grouped OOF: prioritize zero transient false releases,
    # then balanced accuracy and stable-contact recall.
    eligible = [
        row for row in oof_metrics
        if row["transient_both_false_positive_rate"] <= 0.02
    ] or oof_metrics
    selected = max(
        eligible,
        key=lambda row: (row["balanced_accuracy"], row["stable_recall"]),
    )
    full = train_model(
        args.base_checkpoint,
        data,
        np.ones(len(seeds), bool),
        args.steps,
        20261403,
        args.train_scope,
    )
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-contact-servo.v1",
        "state_dict": full.cpu().state_dict(),
        "parameter_count": sum(p.numel() for p in full.parameters()),
        "translation_scale": float(acquisition.TRANSLATION_SCALE),
        "rotation_scale": float(acquisition.ROTATION_SCALE),
        "geometry_scale": float(acquisition.GEOMETRY_SCALE),
        "training_episode_indices": [0, 63],
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "training_only_privileged_labels": ["future_three_frame_contact_stability"],
        "gate_target": "three_frame_persistent_per_prong_contact",
        "recommended_threshold": selected["threshold"],
        "train_scope": args.train_scope,
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in full.parameters()
            if parameter.requires_grad
        ),
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_contact_servo.pt")
    current_count = current.numpy().sum(1)
    stable_count = target.numpy().sum(1)
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-rollout-stability-gate-cv.v1",
        "optimization_seed_range": [730000, 730063],
        "rollout_roots": [str(path) for path in args.rollout_root],
        "rollout_seeds": unique_seeds.tolist(),
        "samples": int(len(seeds)),
        "horizon_frames": args.horizon,
        "current_contact_class_counts_0_1_2": [
            int(np.sum(current_count == index)) for index in range(3)
        ],
        "stable_contact_class_counts_0_1_2": [
            int(np.sum(stable_count == index)) for index in range(3)
        ],
        "folds": folds,
        "oof_threshold_metrics": oof_metrics,
        "selected_threshold": selected["threshold"],
        "selected_oof_metrics": selected,
        "parameter_count": checkpoint["parameter_count"],
        "train_scope": args.train_scope,
        "trainable_parameter_count": checkpoint["trainable_parameter_count"],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
