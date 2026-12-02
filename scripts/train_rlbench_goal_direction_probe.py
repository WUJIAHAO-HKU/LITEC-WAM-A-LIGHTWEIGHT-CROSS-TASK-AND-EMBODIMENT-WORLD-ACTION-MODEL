"""Train a read-only probe for task-terminal EE direction from EI-WAM context.

The probe cannot alter the policy.  It uses only train demonstrations, selects on
episode-disjoint offline validation, and reports held-out train-seed recovery
directions as a separate generalization diagnostic.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_rlbench import build_backbone, load_torch


def pose_lookup(dataset: RLBenchEIWAMDataset) -> dict[tuple[str, int], np.ndarray]:
    return {
        (episode.task, episode.episode_index):
        np.load(episode.path / "ee_pose.npy")[:, :3].astype(np.float32)
        for episode in dataset.episodes
    }


def targets(raw: dict, poses: dict[tuple[str, int], np.ndarray], device: torch.device):
    episode_indices = raw["episode_index"].tolist()
    timesteps = raw["timestep"].tolist()
    deltas = np.stack([
        poses[(task, int(index))][-1] - poses[(task, int(index))][int(timestep)]
        for task, index, timestep in zip(raw["task"], episode_indices, timesteps)
    ])
    delta = torch.from_numpy(deltas).to(device)
    distance = delta.norm(dim=-1)
    direction = F.normalize(delta, dim=-1, eps=1e-6)
    valid = distance > 0.03
    return direction, valid


def model_batch(raw: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in raw.items()
            if isinstance(value, torch.Tensor)}


@torch.no_grad()
def evaluate(
    model: RLBenchIsolatedSparseRouteWAM,
    probe: nn.Module,
    loader: DataLoader,
    poses: dict[tuple[str, int], np.ndarray],
    device: torch.device,
    max_batches: int,
) -> dict:
    probe.eval()
    per_task: dict[str, list[float]] = defaultdict(list)
    for batch_index, raw in enumerate(loader):
        if batch_index >= max_batches:
            break
        direction, valid = targets(raw, poses, device)
        if not bool(valid.any()):
            continue
        context = model.encode_rlbench_context(model_batch(raw, device))
        prediction = F.normalize(probe(context), dim=-1, eps=1e-6)
        cosine = (prediction * direction).sum(dim=-1).cpu().numpy()
        mask = valid.cpu().numpy()
        for task, score, keep in zip(raw["task"], cosine, mask):
            if keep:
                per_task[str(task)].append(float(score))
    scores = {task: float(np.mean(values)) for task, values in sorted(per_task.items())}
    counts = {task: len(values) for task, values in sorted(per_task.items())}
    return {
        "task_macro_cosine": float(np.mean(list(scores.values()))) if scores else float("nan"),
        "per_task_cosine": scores,
        "per_task_counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.val_batches) < 1:
        raise ValueError("training sizes must be positive")
    torch.manual_seed(20260913)
    np.random.seed(20260913)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_torch(args.adapter)
    config = checkpoint["ei_config"]
    highres_size = int(config.get("highres_query_grid_size", 0))
    if (args.highres_spatial_cache_root is None) != (highres_size == 0):
        raise ValueError("probe cache must match adapter high-resolution architecture")
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(load_torch(args.base_checkpoint)),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config["spatial_grid_size"]),
        spatial_encoder_kind=str(config["spatial_encoder_kind"]),
        highres_query_grid_size=highres_size,
        task_action_rank=int(config["task_action_rank"]),
        action_tempo_hidden=int(config.get("action_tempo_hidden", 0)),
        action_tempo_mean_xyz=config.get("action_tempo_mean_xyz"),
        action_tempo_std_xyz=config.get("action_tempo_std_xyz"),
        action_residual_hidden=int(config.get("action_residual_hidden", 0)),
        action_residual_mean_xyz=config.get("action_residual_mean_xyz"),
        action_residual_std_xyz=config.get("action_residual_std_xyz"),
        action_residual_max_m=float(config.get("action_residual_max_m", 0.025)),
    ).to(device)
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    probe = nn.Sequential(
        nn.Linear(model.hidden, 128), nn.SiLU(), nn.Linear(128, 3),
    ).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.learning_rate, weight_decay=0.001)
    data_kwargs = {
        "feature_cache_root": args.feature_cache_root,
        "spatial_cache_root": args.spatial_cache_root,
        "spatial_grid_size": int(config["spatial_grid_size"]),
        "highres_spatial_cache_root": args.highres_spatial_cache_root,
        "highres_query_grid_size": highres_size,
    }
    train = RLBenchEIWAMDataset.from_manifest(args.manifest, split="train", **data_kwargs)
    val = RLBenchEIWAMDataset.from_manifest(args.manifest, split="val", **data_kwargs)
    full = RLBenchEIWAMDataset.from_manifest(
        args.full_manifest, split="train", tasks=[
            "reach_target", "close_box", "close_microwave"
        ], **data_kwargs,
    )
    heldout_indices = [
        index for index, window in enumerate(full.windows)
        if (
            full.episodes[window.episode_index].min_training_timestep > 0
            and 12 <= (full.episodes[window.episode_index].episode_index - 3000) // 16 <= 15
            and window.timestep == full.episodes[window.episode_index].min_training_timestep
        )
    ]
    if len(heldout_indices) != 16:
        raise RuntimeError(f"expected 16 held-out contextual handoffs, found {len(heldout_indices)}")
    train_poses, val_poses, full_poses = (
        pose_lookup(dataset) for dataset in (train, val, full)
    )
    weights = train.sampling_weights("task-phase-source-balanced")
    weights *= torch.tensor([
        4.0 if train.episodes[window.episode_index].episode_index >= 3000 else 1.0
        for window in train.windows
    ], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=max(1, args.workers // 2))
    heldout_loader = DataLoader(Subset(full, heldout_indices), batch_size=args.batch_size,
                                shuffle=False, num_workers=0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    iterator = iter(train_loader)
    history = []
    for step in range(1, args.steps + 1):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            raw = next(iterator)
        direction, valid = targets(raw, train_poses, device)
        with torch.no_grad():
            context = model.encode_rlbench_context(model_batch(raw, device))
        probe.train()
        prediction = F.normalize(probe(context), dim=-1, eps=1e-6)
        cosine = (prediction * direction).sum(dim=-1)
        loss = ((1.0 - cosine) * valid.float()).sum() / valid.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            validation = evaluate(model, probe, val_loader, val_poses, device, args.val_batches)
            heldout = evaluate(model, probe, heldout_loader, full_poses, device, 100)
            row = {"step": step, "train_direction_loss": float(loss.detach()),
                   "validation": validation, "heldout_contextual": heldout}
            history.append(row)
            print(json.dumps(row), flush=True)
            if validation["task_macro_cosine"] > best:
                best = validation["task_macro_cosine"]
                torch.save({
                    "schema": "sparseroute-wam.rlbench-goal-direction-probe.v1",
                    "policy_adapter": str(args.adapter.resolve()),
                    "selection_split": "offline_val_64to71",
                    "heldout_contextual_source_indices": [12, 13, 14, 15],
                    "test_data_used": False,
                    "probe": {
                        name: value.detach().cpu()
                        for name, value in probe.state_dict().items()
                    },
                    "validation": validation,
                    "heldout_contextual": heldout,
                    "step": step,
                }, args.output_dir / "goal_probe_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "best_validation_task_macro_cosine": best,
        "parameter_count": sum(parameter.numel() for parameter in probe.parameters()),
        "policy_frozen": True,
        "history": history,
    }, indent=2))


if __name__ == "__main__":
    main()
