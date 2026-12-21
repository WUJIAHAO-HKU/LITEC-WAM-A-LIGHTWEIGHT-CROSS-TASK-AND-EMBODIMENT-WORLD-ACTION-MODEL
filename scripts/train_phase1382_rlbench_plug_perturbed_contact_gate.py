#!/usr/bin/env python3
"""Train a compact Plug contact gate with train-only hard negatives.

The gate combines successful train-replay frames with SE(3)-perturbed terminal
frames from the same optimization episodes.  Perturbed one-prong contacts are
explicitly upweighted because they are the deployment failure mode.  Runtime
inputs remain dual-view RGB-D and observed EE pose; simulator contacts are
training-only labels.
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


def load_data(exact_root: Path, perturbed_root: Path):
    values = {key: [] for key in (
        "front", "wrist", "state", "detected", "episode", "source"
    )}
    roots = ((exact_root, "exact"), (perturbed_root, "perturbed"))
    for root, source in roots:
        paths = sorted(root.glob("shard_*/episode_*.npz"))
        if not paths:
            raise FileNotFoundError(f"no episode shards under {root}")
        for path in paths:
            with np.load(path, allow_pickle=False) as sample:
                if source == "exact" and not bool(sample["exact_replay_success"]):
                    continue
                if "detected" not in sample.files or len(sample["detected"]) == 0:
                    continue
                episode = int(np.asarray(sample["episode_index"]).reshape(-1)[0])
                for index in range(len(sample["detected"])):
                    pose = np.asarray(sample["ee_pose"][index], np.float32)
                    values["front"].append(terminal.view_tensor(
                        sample["front_rgb"][index],
                        sample["front_point_cloud"][index],
                        pose,
                        False,
                    ))
                    values["wrist"].append(terminal.view_tensor(
                        sample["wrist_rgb"][index],
                        sample["wrist_point_cloud"][index],
                        pose,
                        True,
                    ))
                    values["state"].append(np.concatenate((
                        (pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE,
                        pose[3:7],
                    )).astype(np.float32))
                    values["detected"].append(
                        np.asarray(sample["detected"][index], np.float32)
                    )
                    values["episode"].append(episode)
                    values["source"].append(source)
    tensors = tuple(
        torch.from_numpy(np.stack(values[key]).astype(np.float32))
        for key in ("front", "wrist", "state", "detected")
    )
    return tensors + (
        np.asarray(values["episode"], np.int64),
        np.asarray(values["source"]),
    )


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_model(data, train_mask: np.ndarray, steps: int, seed: int):
    set_deterministic(seed)
    model = acquisition.PlugContactServo().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=3e-4)
    front, wrist, state, detected = data
    ids = torch.from_numpy(np.flatnonzero(train_mask)).long()
    labels = detected[ids]
    contact_count = labels.sum(1)
    # One-contact examples are the hardest and most safety-critical negatives.
    sampling = torch.where(
        contact_count == 1,
        torch.full_like(contact_count, 7.0),
        torch.where(
            contact_count == 2,
            torch.full_like(contact_count, 4.0),
            torch.ones_like(contact_count),
        ),
    )
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        selected = ids[
            torch.multinomial(
                sampling, min(192, len(ids)), True, generator=generator
            )
        ]
        f = front[selected].cuda(non_blocking=True).clone()
        w = wrist[selected].cuda(non_blocking=True).clone()
        s = state[selected].cuda(non_blocking=True)
        y = detected[selected].cuda(non_blocking=True)
        brightness = (
            0.92
            + 0.16
            * torch.rand((len(selected), 1, 1, 1), generator=generator)
        ).cuda()
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        _, _, logits = model(f, w, s)
        per_sensor = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        batch_contact_count = y.sum(1)
        hard_weight = torch.where(
            batch_contact_count == 1,
            torch.full_like(batch_contact_count, 2.5),
            torch.ones_like(batch_contact_count),
        )
        loss = (per_sensor.mean(1) * hard_weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model, data, ids: np.ndarray) -> np.ndarray:
    front, wrist, state, _ = data
    outputs = []
    for start in range(0, len(ids), 256):
        selected = torch.from_numpy(ids[start : start + 256]).long()
        _, _, logits = model(
            front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()
        )
        outputs.append(logits.cpu())
    logits = torch.cat(outputs).numpy()
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def balanced_accuracy(target: np.ndarray, prediction: np.ndarray) -> float:
    recalls = []
    for label in (False, True):
        mask = target == label
        if mask.any():
            recalls.append(float(np.mean(prediction[mask] == label)))
    return float(np.mean(recalls))


def threshold_metrics(
    probability: np.ndarray,
    detected: np.ndarray,
    source: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    decision = probability >= threshold
    contact_count = detected.sum(1)
    both_target = contact_count == 2
    both_prediction = decision.all(1)
    negative = ~both_target
    one_contact = contact_count == 1
    no_contact = contact_count == 0
    return {
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy(both_target, both_prediction),
        "recall": float(np.mean(both_prediction[both_target])) if both_target.any() else 0.0,
        "false_positive_rate": float(np.mean(both_prediction[negative])) if negative.any() else 0.0,
        "one_contact_false_positive_rate": (
            float(np.mean(both_prediction[one_contact])) if one_contact.any() else 0.0
        ),
        "no_contact_false_positive_rate": (
            float(np.mean(both_prediction[no_contact])) if no_contact.any() else 0.0
        ),
        "perturbed_balanced_accuracy": balanced_accuracy(
            both_target[source == "perturbed"],
            both_prediction[source == "perturbed"],
        ),
        "detections": int(both_prediction.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact-root", type=Path, required=True)
    parser.add_argument("--perturbed-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    front, wrist, state, detected, episode, source = load_data(
        args.exact_root, args.perturbed_root
    )
    data = (front, wrist, state, detected)
    oof_probability = np.zeros((len(episode), 2), np.float32)
    fold_rows = []
    for fold in range(4):
        train_mask = episode % 4 != fold
        ids = np.flatnonzero(~train_mask)
        model = train_model(data, train_mask, args.steps, 20261382 + fold)
        probability = predict(model, data, ids)
        oof_probability[ids] = probability
        rows = [
            threshold_metrics(
                probability,
                detected[ids].numpy().astype(bool),
                source[ids],
                threshold,
            )
            for threshold in (0.50, 0.65, 0.75, 0.85, 0.90, 0.95)
        ]
        fold_row = {
            "fold": fold,
            "validation_episodes": int(len(np.unique(episode[ids]))),
            "samples": int(len(ids)),
            "threshold_metrics": rows,
        }
        fold_rows.append(fold_row)
        print(json.dumps(fold_row), flush=True)

    detected_np = detected.numpy().astype(bool)
    oof_rows = [
        threshold_metrics(oof_probability, detected_np, source, threshold)
        for threshold in (0.50, 0.65, 0.75, 0.85, 0.90, 0.95)
    ]
    full = train_model(data, np.ones(len(episode), bool), args.steps, 20261389)
    checkpoint = {
        "schema": "sparseroute-wam.rlbench-plug-contact-servo.v1",
        "state_dict": full.cpu().state_dict(),
        "parameter_count": sum(p.numel() for p in full.parameters()),
        "translation_scale": float(acquisition.TRANSLATION_SCALE),
        "rotation_scale": float(acquisition.ROTATION_SCALE),
        "geometry_scale": float(acquisition.GEOMETRY_SCALE),
        "training_episode_indices": [0, 63],
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "training_only_privileged_labels": ["two_contact_events"],
        "gate_target": "per_prong_contact_with_perturbed_hard_negatives",
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_contact_servo.pt")
    counts = detected_np.sum(1)
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-perturbed-contact-gate-cv.v1",
        "episodes": int(len(np.unique(episode))),
        "samples": int(len(episode)),
        "exact_samples": int(np.sum(source == "exact")),
        "perturbed_samples": int(np.sum(source == "perturbed")),
        "contact_class_counts_0_1_2": [int(np.sum(counts == i)) for i in range(3)],
        "folds": fold_rows,
        "oof_threshold_metrics": oof_rows,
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
