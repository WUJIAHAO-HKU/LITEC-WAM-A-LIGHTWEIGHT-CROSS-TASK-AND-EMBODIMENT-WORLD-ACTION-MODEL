#!/usr/bin/env python3
"""Train a compact dual-view spatial geometry expert for RLBench Plug.

The expert receives only front/wrist RGB-D and the observed EE pose at runtime.
Train-only simulator geometry supervises two soft keypoints per view (socket-hole
centre and held-prong centre) plus their world-frame translation/rotation
residual. Episode-grouped cross-validation prevents frame leakage.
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


TRANSLATION_SCALE = np.float32(0.05)
ROTATION_SCALE = np.float32(0.25)


def nearest_uv(points: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    cloud = np.asarray(points, np.float32)
    finite = np.all(np.isfinite(cloud), axis=2)
    error = np.sum((cloud - np.asarray(xyz, np.float32)) ** 2, axis=2)
    error[~finite] = np.inf
    index = int(np.argmin(error))
    v, u = np.unravel_index(index, error.shape)
    return np.asarray([u, v], np.float32)


def load_data(
    root: Path | tuple[Path, ...],
    include_failures: bool = False,
    max_episode_index: int = 63,
    terminal_max_frames: int | None = None,
    maximum_residual_m: float | None = None,
):
    values = {key: [] for key in (
        "front", "wrist", "state", "front_uv", "wrist_uv", "geometry",
        "hole", "prong",
        "episode", "frames_to_release", "contact_state",
    )}
    roots = (root,) if isinstance(root, Path) else root
    paths = sorted(
        path
        for data_root in roots
        for path in data_root.glob("shard_*/episode_*.npz")
    )
    if not paths:
        raise FileNotFoundError(f"no phase1301 shards under {root}")
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coords = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(np.float32)
    episodes = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as sample:
            episode = int(sample["episode_index"])
            if episode > max_episode_index:
                continue
            is_perturbed_geometry = (
                "perturbed_geometry" in sample.files
                and bool(sample["perturbed_geometry"])
            )
            if (
                not include_failures
                and not bool(sample["exact_replay_success"])
                and not is_perturbed_geometry
            ):
                continue
            episodes += 1
            for index in range(len(sample["source_frame"])):
                frames_to_release = int(sample["frames_to_release"][index])
                center_residual = np.asarray(
                    sample["center_residual"][index], np.float32
                )
                if (
                    terminal_max_frames is not None
                    and frames_to_release > terminal_max_frames
                ):
                    continue
                if (
                    maximum_residual_m is not None
                    and float(np.linalg.norm(center_residual))
                    > maximum_residual_m
                ):
                    continue
                pose = np.asarray(sample["ee_pose"][index], np.float32)
                front_points = np.asarray(
                    sample["front_point_cloud"][index], np.float32
                )
                wrist_points = np.asarray(
                    sample["wrist_point_cloud"][index], np.float32
                )
                prong_center = np.asarray(
                    sample["prong_positions"][index], np.float32
                ).mean(0)
                hole_center = np.asarray(
                    sample["hole_positions"][index], np.float32
                ).mean(0)
                front = terminal.view_tensor(
                    sample["front_rgb"][index], front_points, pose, False
                )
                wrist = terminal.view_tensor(
                    sample["wrist_rgb"][index], wrist_points, pose, True
                )
                values["front"].append(np.concatenate((front, coords), axis=0))
                values["wrist"].append(np.concatenate((wrist, coords), axis=0))
                values["state"].append(np.concatenate((
                    (pose[:3] - terminal.FRONT_CENTER) / terminal.FRONT_SCALE,
                    pose[3:7],
                )).astype(np.float32))
                targets = np.stack((hole_center, prong_center))
                values["front_uv"].append(np.stack([
                    nearest_uv(front_points, target) for target in targets
                ]))
                values["wrist_uv"].append(np.stack([
                    nearest_uv(wrist_points, target) for target in targets
                ]))
                values["geometry"].append(np.concatenate((
                    center_residual / TRANSLATION_SCALE,
                    np.asarray(sample["pair_rotation_vector"][index], np.float32)
                    / ROTATION_SCALE,
                )))
                values["hole"].append(
                    ((hole_center - terminal.FRONT_CENTER) / terminal.FRONT_SCALE)
                    .astype(np.float32)
                )
                values["prong"].append(
                    ((prong_center - terminal.FRONT_CENTER) / terminal.FRONT_SCALE)
                    .astype(np.float32)
                )
                values["episode"].append(episode)
                values["frames_to_release"].append(frames_to_release)
                values["contact_state"].append(int(
                    np.asarray(sample["detected"][index], np.int64).sum()
                ))
    tensors = tuple(
        torch.from_numpy(np.stack(values[key]).astype(np.float32))
        for key in (
            "front", "wrist", "state", "front_uv", "wrist_uv", "geometry",
            "hole", "prong",
        )
    )
    return tensors + (
        np.asarray(values["episode"], np.int64),
        np.asarray(values["frames_to_release"], np.int64),
        np.asarray(values["contact_state"], np.int64),
        episodes,
    )


class SpatialKeypointEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(80, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.heatmap = nn.Conv2d(24, 2, 1)

    def forward(self, value: torch.Tensor):
        a = self.enc1(value)
        b = self.enc2(a)
        c = self.enc3(b)
        d = self.dec2(torch.cat((
            F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False),
            b,
        ), dim=1))
        e = self.dec1(torch.cat((
            F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False),
            a,
        ), dim=1))
        logits = self.heatmap(e).flatten(2)
        probability = torch.softmax(logits, dim=2)
        summary = torch.einsum("bkp,bcp->bkc", probability, e.flatten(2))
        return logits, summary.flatten(1)


class PlugSpatialGeometry(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.front = SpatialKeypointEncoder()
        self.wrist = SpatialKeypointEncoder()
        self.head = nn.Sequential(
            nn.Linear(2 * 2 * 24 + 7, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Dropout(0.05), nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 6),
        )

    def forward(self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor):
        front_logits, front_feature = self.front(front)
        wrist_logits, wrist_feature = self.wrist(wrist)
        geometry = self.head(torch.cat((front_feature, wrist_feature, state), dim=1))
        return geometry, front_logits, wrist_logits


class FactorizedPlugSpatialGeometry(nn.Module):
    """Predict socket and prong centres separately before differencing."""

    def __init__(self) -> None:
        super().__init__()
        self.front = SpatialKeypointEncoder()
        self.wrist = SpatialKeypointEncoder()
        self.hole_head = nn.Sequential(
            nn.Linear(2 * 24 + 7, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Dropout(0.05), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3),
        )
        self.prong_head = nn.Sequential(
            nn.Linear(2 * 24 + 7, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Dropout(0.05), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3),
        )
        self.rotation_head = nn.Sequential(
            nn.Linear(2 * 2 * 24 + 7, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Dropout(0.05), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3),
        )
        self.register_buffer(
            "front_scale", torch.from_numpy(terminal.FRONT_SCALE.copy())
        )

    def forward_with_components(
        self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor
    ):
        front_logits, front_feature = self.front(front)
        wrist_logits, wrist_feature = self.wrist(wrist)
        hole = self.hole_head(torch.cat((front_feature, state), dim=1))
        prong = self.prong_head(torch.cat((wrist_feature, state), dim=1))
        residual = (
            (hole - prong) * self.front_scale[None]
            / float(TRANSLATION_SCALE)
        )
        rotation = self.rotation_head(
            torch.cat((front_feature, wrist_feature, state), dim=1)
        )
        return (
            torch.cat((residual, rotation), dim=1),
            front_logits, wrist_logits, hole, prong,
        )

    def forward(self, front: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor):
        geometry, front_logits, wrist_logits, _, _ = self.forward_with_components(
            front, wrist, state
        )
        return geometry, front_logits, wrist_logits


def expected_uv(logits: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits, dim=2).reshape(-1, 2, 64, 64)
    axis = torch.arange(64, device=logits.device, dtype=logits.dtype)
    u = (probability.sum(2) * axis[None, None]).sum(2)
    v = (probability.sum(3) * axis[None, None]).sum(2)
    return torch.stack((u, v), dim=2)


def target_distribution(uv: torch.Tensor, sigma: float = 1.5) -> torch.Tensor:
    axis = torch.arange(64, device=uv.device, dtype=uv.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    squared = (
        (xx[None, None] - uv[:, :, 0, None, None]).square()
        + (yy[None, None] - uv[:, :, 1, None, None]).square()
    )
    value = torch.exp(-0.5 * squared / (sigma * sigma)).flatten(2)
    return value / value.sum(2, keepdim=True).clamp_min(1e-8)


def transform_view(
    value: torch.Tensor, uv: torch.Tensor, shift: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    theta = torch.eye(2, 3, device=value.device, dtype=value.dtype)[None].repeat(
        len(value), 1, 1
    )
    theta[:, 0, 2] = -2.0 * shift[:, 0] / 63.0
    theta[:, 1, 2] = -2.0 * shift[:, 1] / 63.0
    grid = F.affine_grid(theta, value.shape, align_corners=True)
    shifted = F.grid_sample(
        value, grid, align_corners=True, padding_mode="zeros"
    )
    target = (uv + shift[:, None]).clamp(0, 63)
    return shifted, target


def train_model(
    data, train_mask: np.ndarray, steps: int, seed: int,
    factorized: bool = False, contact_balance: bool = False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (
        FactorizedPlugSpatialGeometry() if factorized else PlugSpatialGeometry()
    ).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    (
        front, wrist, state, front_uv, wrist_uv, geometry, hole, prong,
        distance, contact_state,
    ) = data
    device_data = tuple(value.cuda(non_blocking=True) for value in (
        front, wrist, state, front_uv, wrist_uv, geometry, hole, prong,
    ))
    (
        front_d, wrist_d, state_d, front_uv_d, wrist_uv_d, geometry_d,
        hole_d, prong_d,
    ) = device_data
    contact_state_d = contact_state.cuda(non_blocking=True)
    ids = torch.from_numpy(np.flatnonzero(train_mask)).long()
    sampling = (
        1.0 + 3.0 * (distance[ids] <= 8).float()
        + 6.0 * (distance[ids] <= 2).float()
        + 4.0 * (
            torch.linalg.vector_norm(
                geometry[ids, :3] * float(TRANSLATION_SCALE), dim=1
            ) >= 0.015
        ).float()
        + 6.0 * (
            torch.linalg.vector_norm(
                geometry[ids, :3] * float(TRANSLATION_SCALE), dim=1
            ) >= 0.030
        ).float()
    )
    if contact_balance:
        sampling = sampling + (
            4.0 * (contact_state[ids] == 1).float()
            + 8.0 * (contact_state[ids] == 2).float()
        )
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        sampled = torch.multinomial(
            sampling, min(64, len(ids)), True
        )
        selected = ids[sampled].cuda(non_blocking=True)
        f = front_d[selected].clone()
        w = wrist_d[selected].clone()
        s = state_d[selected]
        f_uv = front_uv_d[selected].clone()
        w_uv = wrist_uv_d[selected].clone()
        target_geometry = geometry_d[selected]
        target_hole = hole_d[selected]
        target_prong = prong_d[selected]
        f_shift = torch.randint(
            -3, 4, (len(selected), 2), generator=generator, device="cuda"
        ).to(f.dtype)
        w_shift = torch.randint(
            -3, 4, (len(selected), 2), generator=generator, device="cuda"
        ).to(w.dtype)
        f, f_uv = transform_view(f, f_uv, f_shift)
        w, w_uv = transform_view(w, w_uv, w_shift)
        brightness = 0.9 + 0.2 * torch.rand(
            (len(selected), 1, 1, 1), generator=generator, device="cuda"
        )
        f[:, :3] = (f[:, :3] * brightness).clamp(0, 1)
        w[:, :3] = (w[:, :3] * brightness).clamp(0, 1)
        if factorized:
            prediction, f_logits, w_logits, hole_prediction, prong_prediction = (
                model.forward_with_components(f, w, s)
            )
        else:
            prediction, f_logits, w_logits = model(f, w, s)
        f_distribution = target_distribution(f_uv)
        w_distribution = target_distribution(w_uv)
        heatmap = -(
            f_distribution * torch.log_softmax(f_logits, dim=2)
        ).sum(2).mean() - (
            w_distribution * torch.log_softmax(w_logits, dim=2)
        ).sum(2).mean()
        localization = (
            ((expected_uv(f_logits) - f_uv) / 64.0).square().mean()
            + ((expected_uv(w_logits) - w_uv) / 64.0).square().mean()
        )
        center_per_sample = F.smooth_l1_loss(
            prediction[:, :3], target_geometry[:, :3], beta=0.04,
            reduction="none",
        ).mean(1)
        if contact_balance:
            selected_contact = contact_state_d[selected]
            center_per_sample = center_per_sample * (
                1.0 + 2.0 * (selected_contact == 1).float()
                + 4.0 * (selected_contact == 2).float()
            )
        center = center_per_sample.mean()
        rotation = F.smooth_l1_loss(
            prediction[:, 3:], target_geometry[:, 3:], beta=0.04
        )
        factorized_loss = torch.zeros((), device="cuda")
        if factorized:
            factorized_loss = (
                F.smooth_l1_loss(hole_prediction, target_hole, beta=0.02)
                + F.smooth_l1_loss(prong_prediction, target_prong, beta=0.02)
            )
        loss = (
            heatmap + 10.0 * localization + 6.0 * center + rotation
            + 4.0 * factorized_loss
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(model: PlugSpatialGeometry, data, ids: np.ndarray):
    front, wrist, state = data[:3]
    output = []
    front_pixels, wrist_pixels = [], []
    for start in range(0, len(ids), 128):
        selected = torch.from_numpy(ids[start:start + 128]).long()
        geometry, front_logits, wrist_logits = model(
            front[selected].cuda(), wrist[selected].cuda(), state[selected].cuda()
        )
        output.append(geometry.cpu())
        front_pixels.append(expected_uv(front_logits).cpu())
        wrist_pixels.append(expected_uv(wrist_logits).cpu())
    return (
        torch.cat(output).numpy(), torch.cat(front_pixels).numpy(),
        torch.cat(wrist_pixels).numpy(),
    )


def metric_rows(
    prediction, target, distance, front_pred, front_uv, wrist_pred, wrist_uv,
    contact_state=None,
):
    center_error = np.linalg.norm(
        (prediction[:, :3] - target[:, :3]) * TRANSLATION_SCALE, axis=1
    ) * 1000.0
    rotation_error = np.linalg.norm(
        (prediction[:, 3:] - target[:, 3:]) * ROTATION_SCALE, axis=1
    ) * 180.0 / math.pi
    near = distance <= 8
    row = {
        "samples": int(len(prediction)),
        "near_release_samples": int(near.sum()),
        "center_mean_mm": float(center_error.mean()),
        "center_median_mm": float(np.median(center_error)),
        "center_p90_mm": float(np.percentile(center_error, 90)),
        "rotation_mean_deg": float(rotation_error.mean()),
        "rotation_median_deg": float(np.median(rotation_error)),
        "rotation_p90_deg": float(np.percentile(rotation_error, 90)),
        "near_center_mean_mm": float(center_error[near].mean()),
        "near_center_median_mm": float(np.median(center_error[near])),
        "near_center_p90_mm": float(np.percentile(center_error[near], 90)),
        "near_rotation_mean_deg": float(rotation_error[near].mean()),
        "near_rotation_median_deg": float(np.median(rotation_error[near])),
        "near_rotation_p90_deg": float(np.percentile(rotation_error[near], 90)),
        "front_uv_mean_px": float(np.linalg.norm(front_pred - front_uv, axis=2).mean()),
        "wrist_uv_mean_px": float(np.linalg.norm(wrist_pred - wrist_uv, axis=2).mean()),
    }
    if contact_state is not None:
        for state, name in ((0, "no_contact"), (1, "one_contact"), (2, "both_contact")):
            mask = np.asarray(contact_state) == state
            row[f"{name}_samples"] = int(mask.sum())
            row[f"{name}_center_mean_mm"] = (
                float(center_error[mask].mean()) if mask.any() else None
            )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--additional-data-root", type=Path, action="append", default=[]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--include-failures",
        action="store_true",
        help="use valid geometry labels from every optimization episode",
    )
    parser.add_argument("--terminal-max-frames", type=int, default=None)
    parser.add_argument("--maximum-residual-m", type=float, default=None)
    parser.add_argument("--factorized", action="store_true")
    parser.add_argument("--contact-balance", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    loaded = load_data(
        tuple([args.data_root, *args.additional_data_root]),
        include_failures=args.include_failures,
        max_episode_index=63, terminal_max_frames=args.terminal_max_frames,
        maximum_residual_m=args.maximum_residual_m,
    )
    front, wrist, state, front_uv, wrist_uv, geometry, hole, prong = loaded[:8]
    episode, distance, contact_state, episodes = loaded[8:]
    data = (
        front, wrist, state, front_uv, wrist_uv, geometry, hole, prong,
        torch.from_numpy(distance).long(), torch.from_numpy(contact_state).long(),
    )
    folds = []
    for fold in range(4):
        train_mask = episode % 4 != fold
        ids = np.flatnonzero(~train_mask)
        model = train_model(
            data, train_mask, args.steps, 20261201 + fold, args.factorized,
            args.contact_balance,
        )
        prediction, front_prediction, wrist_prediction = predict(model, data, ids)
        row = metric_rows(
            prediction, geometry[ids].numpy(), distance[ids],
            front_prediction, front_uv[ids].numpy(),
            wrist_prediction, wrist_uv[ids].numpy(),
            contact_state[ids],
        )
        row.update({
            "fold": fold,
            "validation_episodes": int(len(np.unique(episode[ids]))),
        })
        folds.append(row)
        print(json.dumps(row), flush=True)
    full = train_model(
        data, np.ones(len(episode), bool), args.steps, 20261209,
        args.factorized, args.contact_balance,
    )
    checkpoint = {
        "schema": (
            "sparseroute-wam.rlbench-plug-factorized-spatial-geometry.v2"
            if args.factorized
            else "sparseroute-wam.rlbench-plug-spatial-geometry.v1"
        ),
        "state_dict": full.cpu().state_dict(),
        "translation_scale": float(TRANSLATION_SCALE),
        "rotation_scale": float(ROTATION_SCALE),
        "parameter_count": sum(parameter.numel() for parameter in full.parameters()),
        "training_episode_indices": [0, 63],
        "includes_failed_replay_geometry": bool(args.include_failures),
        "terminal_max_frames": args.terminal_max_frames,
        "maximum_residual_m": args.maximum_residual_m,
        "additional_data_roots": [str(path) for path in args.additional_data_root],
        "factorized_hole_prong_prediction": bool(args.factorized),
        "contact_balanced_training": bool(args.contact_balance),
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "training_only_privileged_labels": [
            "two_prong_positions", "two_hole_positions"
        ],
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    torch.save(checkpoint, args.out / "plug_spatial_geometry.pt")
    summary = {
        "schema": "sparseroute-wam.rlbench-plug-spatial-geometry-cv.v1",
        "episodes": episodes,
        "samples": len(episode),
        "folds": folds,
        "mean_cv_near_center_mm": float(np.mean([
            row["near_center_mean_mm"] for row in folds
        ])),
        "mean_cv_near_rotation_deg": float(np.mean([
            row["near_rotation_mean_deg"] for row in folds
        ])),
        "mean_cv_near_rotation_p90_deg": float(np.mean([
            row["near_rotation_p90_deg"] for row in folds
        ])),
        "mean_cv_front_uv_px": float(np.mean([
            row["front_uv_mean_px"] for row in folds
        ])),
        "mean_cv_wrist_uv_px": float(np.mean([
            row["wrist_uv_mean_px"] for row in folds
        ])),
        "parameter_count": int(checkpoint["parameter_count"]),
        "optimization_episode_indices": [0, 63],
        "includes_failed_replay_geometry": bool(args.include_failures),
        "terminal_max_frames": args.terminal_max_frames,
        "maximum_residual_m": args.maximum_residual_m,
        "additional_data_roots": [str(path) for path in args.additional_data_root],
        "factorized_hole_prong_prediction": bool(args.factorized),
        "contact_balanced_training": bool(args.contact_balance),
        "contact_state_counts": {
            str(state): int((contact_state == state).sum()) for state in (0, 1, 2)
        },
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
