#!/usr/bin/env python3
"""Train a 1-step learned RGB-D action route on split-safe EI-WAM trajectories."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sparseroute_wam.models.rlbench_keypose_route import RLBenchPointRoute
from train_phase121_rlbench_spatial_keypose_route import relative_axis_angle
from train_eiwam_arx5 import file_sha256


TASKS = ("pick_and_lift", "slide_cabinet_open")
SOURCE_MASS = {"original": 0.15, "teacher": 0.40, "recovery": 0.45}
STD = np.asarray([0.02, 0.02, 0.02, 0.10, 0.10, 0.10], np.float32)
GOAL_STD = np.asarray([0.15, 0.15, 0.15, 0.45, 0.45, 0.45], np.float32)


def action_from_states(states: np.ndarray) -> np.ndarray:
    actions = np.zeros((len(states), 7), np.float32)
    actions[:-1, :3] = states[1:, :3] - states[:-1, :3]
    for index in range(len(states) - 1):
        actions[index, 3:6] = relative_axis_angle(
            states[index, 3:7], states[index + 1, 3:7]
        )
    actions[:-1, 6] = (states[1:, 7] >= 0.5).astype(np.float32)
    actions[-1, 6] = states[-1, 7]
    return actions


def stage_goal_from_states(
    states: np.ndarray, minimum: int, task: str
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Use a successful episode's demonstrated contact and completion poses.

    The target pose is a train/validation trajectory label, never a runtime
    simulator object pose.  Inference sees only observations and the learned
    route's goal displacement.
    """
    open_state = np.asarray(states[:, 7]) >= 0.5
    if not open_state[minimum]:
        return None
    closing = np.flatnonzero(open_state[:-1] & ~open_state[1:]) + 1
    closing = closing[closing > minimum]
    if not len(closing):
        return None
    close_index = int(closing[0])
    contact = np.asarray(states[close_index, :7], np.float32)
    completion = np.asarray(states[-1, :7], np.float32)
    actions = np.zeros((len(states), 7), np.float32)
    for step, state in enumerate(states):
        target = contact if step < close_index else completion
        actions[step, :3] = target[:3] - state[:3]
        actions[step, 3:6] = relative_axis_angle(state[3:7], target[3:7])
        if step < close_index:
            far = (np.linalg.norm(actions[step, :3]) > 0.022
                   or np.linalg.norm(actions[step, 3:6]) > 0.20)
            actions[step, 6] = float(far)
        else:
            actions[step, 6] = 0.0
    return actions, contact[:3].copy(), close_index


class DirectRouteDataset(Dataset):
    def __init__(self, data_root: Path, point_root: Path, source: dict,
                 vocabulary: list[str], split: str,
                 target_mode: str = "direct",
                 world_context_root: Path | None = None,
                 world_context_dim: int = 0,
                 selected_tasks: tuple[str, ...] = TASKS,
                 direct_tasks: frozenset[str] = frozenset(),
                 runtime_action_scale: float = 1.0) -> None:
        self.episodes = []
        self.contact_xyz = []
        self.completion_xyz = []
        self.close_index = []
        self.samples = []
        self.tasks = vocabulary
        self.normalizer = GOAL_STD if target_mode == "stage_goal" else STD
        self.target_mode = target_mode
        self.world_context_root = world_context_root
        self.world_context_dim = int(world_context_dim)
        self.direct_tasks = direct_tasks
        self.context_paths = []
        train_end = int(source["train_episode_end"])
        for row in source["mappings"]:
            task = row["task"]
            if task not in selected_tasks:
                continue
            index = int(row["new_index"])
            is_train = index < train_end and row["source_split"] == "train"
            if split == "train" and not is_train:
                continue
            if split == "val" and row["source_split"] != "offline_val":
                continue
            variation = int(row.get("variation", 0 if task == "pick_and_lift" else 1))
            folder = Path(task) / f"variation{variation}"
            stem = f"episode{index}"
            points_path = point_root / folder / f"{stem}.points.npy"
            states_path = point_root / folder / f"{stem}.states.npy"
            points = np.load(points_path, mmap_mode="r")
            states = np.load(states_path, mmap_mode="r")
            if (points.ndim != 3 or points.shape[1:] != (512, 8)
                    or states.shape != (len(points), 8)):
                raise ValueError(f"point/state cache mismatch: {stem}")
            if self.world_context_root is not None:
                context_path = self.world_context_root / folder / f"{stem}.context.npy"
                context = np.load(context_path, mmap_mode="r")
                if context.shape != (len(points), self.world_context_dim):
                    raise ValueError(f"frozen WAM context cache mismatch: {context_path}")
            kind = ("teacher" if row.get("kind") == "successful_trainonly_teacher_rollout"
                    else "recovery" if row.get("kind") == "successful_trainonly_onpolicy_expert_recovery"
                    else "original")
            minimum = int(row.get("min_training_timestep", 0))
            if kind == "recovery" and minimum < 1:
                raise ValueError("recovery prefix was not excluded")
            if task in direct_tasks:
                if kind != "original":
                    raise ValueError("direct-task auxiliary data requires explicit action labels")
                actions = action_from_states(np.asarray(states))
                actions[:, :6] /= runtime_action_scale
                contact_xyz = np.zeros(3, np.float32)
                close_index = None
            elif target_mode == "stage_goal":
                stage_result = stage_goal_from_states(np.asarray(states), minimum,
                                                      task)
                if stage_result is None:
                    continue
                actions, contact_xyz, close_index = stage_result
            elif kind == "original":
                actions = action_from_states(np.asarray(states))
                contact_xyz = np.zeros(3, np.float32)
                close_index = None
            else:
                actions = np.asarray(np.load(Path(row["source"]) / "actions.npy"),
                                     np.float32)
                contact_xyz = np.zeros(3, np.float32)
                close_index = None
            if actions.shape != (len(states), 7) or not np.isfinite(actions).all():
                raise ValueError(f"action target is invalid: {stem}")
            position = len(self.episodes)
            self.episodes.append((points_path, states_path, actions, task, kind))
            if self.world_context_root is not None:
                self.context_paths.append(context_path)
            self.contact_xyz.append(contact_xyz)
            self.completion_xyz.append(np.asarray(states[-1, :3], np.float32).copy())
            self.close_index.append(close_index)
            self.samples.extend((position, step, task, kind)
                                for step in range(minimum, len(states) - 1))
        if not self.samples:
            raise ValueError(f"empty {split} route dataset")
        self._mmap_cache = {}
        self._context_mmap_cache = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, position: int):
        episode_index, step, task, kind = self.samples[position]
        if episode_index not in self._mmap_cache:
            point_path, state_path = self.episodes[episode_index][:2]
            self._mmap_cache[episode_index] = (
                np.load(point_path, mmap_mode="r"),
                np.load(state_path, mmap_mode="r"),
            )
        points, states = self._mmap_cache[episode_index]
        actions = self.episodes[episode_index][2]
        target = actions[step].copy()
        target[:6] /= self.normalizer
        close_step = self.close_index[episode_index]
        near_contact = bool(close_step is not None and 0 < close_step - step <= 24)
        value = {
            "points": torch.from_numpy(np.asarray(points[step], np.float32).copy()),
            "state": torch.from_numpy(np.asarray(states[step], np.float32).copy()),
            "target": torch.from_numpy(target),
            "task_index": torch.tensor(self.tasks.index(task), dtype=torch.long),
            "contact_delta": torch.from_numpy(
                (self.contact_xyz[episode_index] - states[step, :3]).astype(np.float32)
                / 0.5
            ),
            "completion_delta": torch.from_numpy(
                (self.completion_xyz[episode_index] - states[step, :3]).astype(np.float32)
                / 0.5
            ),
            "phase": ("contact" if self.close_index[episode_index] is not None
                      and step < self.close_index[episode_index] else "completion"),
            "near_contact": near_contact,
            "stage_target": task not in self.direct_tasks,
            "task": task, "kind": kind,
        }
        if self.world_context_root is not None:
            if episode_index not in self._context_mmap_cache:
                self._context_mmap_cache[episode_index] = np.load(
                    self.context_paths[episode_index], mmap_mode="r"
                )
            value["world_context"] = torch.from_numpy(
                np.asarray(self._context_mmap_cache[episode_index][step], np.float32).copy()
            )
        return value

    def sampling_weights(self, source_mass: dict[str, float],
                         transition_boost: float = 1.0,
                         near_contact_boost: float = 1.0) -> torch.Tensor:
        counts = Counter((task, kind) for _, _, task, kind in self.samples)
        tasks = set(task for _, _, task, _ in self.samples)
        states_by_episode = [np.load(episode[1], mmap_mode="r")
                             for episode in self.episodes]
        weights = []
        for episode_index, step, task, kind in self.samples:
            available = sum(source_mass[source]
                            for source in source_mass if counts[(task, source)])
            transition = ((self.episodes[episode_index][2][step, 6] >= 0.5)
                          != (states_by_episode[episode_index][step, 7] >= 0.5))
            close_step = self.close_index[episode_index]
            near_contact = bool(close_step is not None and 0 < close_step - step <= 24)
            weights.append(source_mass[kind] / available / counts[(task, kind)]
                           / len(tasks) * (transition_boost if transition else 1.0)
                           * (near_contact_boost if near_contact else 1.0))
        return torch.tensor(weights, dtype=torch.double)


def evaluate(route, loader, device, normalizer: np.ndarray,
             target_mode: str = "direct",
             selected_tasks: tuple[str, ...] = TASKS) -> dict:
    route.eval()
    sums = Counter()
    rows = Counter()
    with torch.inference_mode():
        for batch in loader:
            points = batch["points"].to(device)
            state = batch["state"].to(device)
            task_index = batch["task_index"].to(device)
            target = batch["target"].to(device)
            world_context = (batch["world_context"].to(device)
                             if "world_context" in batch else None)
            if target_mode == "stage_goal":
                output, landmarks, _ = route(
                    points, state, task_index, return_landmarks=True,
                    world_context=world_context,
                )
                landmark_error = (
                    (landmarks[:, 0, :] - batch["contact_delta"].to(device))
                    .abs().mean(dim=1).cpu().numpy() * 0.5
                )
                completion_landmark_error = (
                    (landmarks[:, 1, :2] - batch["completion_delta"].to(device)[:, :2])
                    .abs().mean(dim=1).cpu().numpy() * 0.5
                )
            else:
                output = route(points, state, task_index,
                               world_context=world_context)
                landmark_error = None
                completion_landmark_error = None
            pose_error = ((output[:, :6] - target[:, :6]).abs()
                          * torch.as_tensor(normalizer, device=device)).cpu().numpy()
            predicted_open = (output[:, 6] >= 0).cpu().numpy()
            target_open = (target[:, 6] >= 0.5).cpu().numpy()
            current_open = (state[:, 7] >= 0.5).cpu().numpy()
            for offset, task in enumerate(batch["task"]):
                phase = batch["phase"][offset]
                sums[(task, "translation")] += float(pose_error[offset, :3].mean())
                sums[(task, phase, "translation")] += float(
                    pose_error[offset, :3].mean()
                )
                if bool(batch["near_contact"][offset]):
                    sums[(task, "near_contact", "translation")] += float(
                        pose_error[offset, :3].mean()
                    )
                    rows[(task, "near_contact", "samples")] += 1
                if landmark_error is not None and phase == "contact":
                    sums[(task, "contact", "landmark")] += float(
                        landmark_error[offset]
                    )
                if (completion_landmark_error is not None and phase == "completion"
                        and bool(batch["stage_target"][offset])):
                    sums[(task, "completion", "landmark")] += float(
                        completion_landmark_error[offset]
                    )
                rows[(task, phase, "samples")] += 1
                sums[(task, "rotation")] += float(pose_error[offset, 3:6].mean())
                sums[(task, "gripper")] += int(predicted_open[offset] == target_open[offset])
                rows[(task, "samples")] += 1
                if target_open[offset] != current_open[offset]:
                    sums[(task, "transition")] += int(predicted_open[offset] == target_open[offset])
                    rows[(task, "transitions")] += 1
    per_task = {}
    for task in selected_tasks:
        count = rows[(task, "samples")]
        if count:
            per_task[task] = {
                "samples": count,
                "translation_mae_m": sums[(task, "translation")] / count,
                "contact_translation_mae_m": (
                    sums[(task, "contact", "translation")]
                    / rows[(task, "contact", "samples")]
                    if rows[(task, "contact", "samples")] else None
                ),
                "near_contact_translation_mae_m": (
                    sums[(task, "near_contact", "translation")]
                    / rows[(task, "near_contact", "samples")]
                    if rows[(task, "near_contact", "samples")] else None
                ),
                "contact_landmark_mae_m": (
                    sums[(task, "contact", "landmark")]
                    / rows[(task, "contact", "samples")]
                    if landmark_error is not None
                    and rows[(task, "contact", "samples")] else None
                ),
                "completion_landmark_xy_mae_m": (
                    sums[(task, "completion", "landmark")]
                    / rows[(task, "completion", "samples")]
                    if completion_landmark_error is not None
                    and rows[(task, "completion", "samples")] else None
                ),
                "completion_translation_mae_m": (
                    sums[(task, "completion", "translation")]
                    / rows[(task, "completion", "samples")]
                    if rows[(task, "completion", "samples")] else None
                ),
                "rotation_mae_rad": sums[(task, "rotation")] / count,
                "gripper_accuracy": sums[(task, "gripper")] / count,
                "gripper_transition_recall": (
                    sums[(task, "transition")] / rows[(task, "transitions")]
                    if rows[(task, "transitions")] else None
                ),
            }
    score = float(np.mean([row["translation_mae_m"] +
                           0.03 * (1 - row["gripper_accuracy"])
                           for row in per_task.values()]))
    return {"per_task": per_task, "selection_score": score}


def warm_start(route: RLBenchPointRoute, path: Path, vocabulary: list[str]) -> None:
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("schema") != "sparseroute-wam.rlbench-point-route.v2":
        raise ValueError("warm start must be a non-progress PointRoute v2")
    if checkpoint["tasks"] != vocabulary or int(checkpoint["state_dim"]) != 8:
        raise ValueError("warm start has different task/state vocabulary")
    source = checkpoint["route"]
    target = route.state_dict()
    for key, value in target.items():
        if key not in source and key.startswith("world_context_"):
            continue
        if tuple(value.shape) == tuple(source[key].shape):
            value.copy_(source[key])
        elif key in {"task_up", "task_bias"}:
            value[..., :6].copy_(source[key][..., :6])
            value[..., 6].copy_(source[key][..., 6])
        else:
            raise ValueError(f"incompatible warm-start layer: {key}")
    route.load_state_dict(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", action="append", default=None,
                        help="Train one shared route over these tasks; repeatable.")
    parser.add_argument("--data-task", action="append", default=None,
                        help="Optimize these task rows while keeping every enabled task.")
    parser.add_argument("--train-task-rows-only", action="store_true",
                        help="Freeze shared route; update only selected task rows.")
    parser.add_argument("--direct-task", action="append", default=[],
                        help="Use scaled one-step demonstrations for this task.")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warm-route", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--original-mass", type=float, default=SOURCE_MASS["original"])
    parser.add_argument("--teacher-mass", type=float, default=SOURCE_MASS["teacher"])
    parser.add_argument("--recovery-mass", type=float, default=SOURCE_MASS["recovery"])
    parser.add_argument("--transition-sampling-boost", type=float, default=1.0)
    parser.add_argument("--near-contact-sampling-boost", type=float, default=1.0)
    parser.add_argument("--target-mode", choices=("direct", "stage_goal"), default="direct")
    parser.add_argument("--contact-anchor", action="store_true")
    parser.add_argument("--completion-anchor", action="store_true")
    parser.add_argument("--contact-landmark-loss-weight", type=float, default=0.0)
    parser.add_argument("--contact-attention-loss-weight", type=float, default=0.0)
    parser.add_argument("--completion-landmark-loss-weight", type=float, default=0.0)
    parser.add_argument("--completion-attention-loss-weight", type=float, default=0.0)
    parser.add_argument("--world-context-root", type=Path, default=None)
    parser.add_argument("--world-context-dim", type=int, default=0)
    parser.add_argument("--world-context-kind",
                        choices=("context", "anchor_dynamics_mean"),
                        default="context")
    parser.add_argument("--world-only", action="store_true",
                        help="Warm-start point route; train only frozen-WAM context residual.")
    args = parser.parse_args()
    selected_tasks = tuple(args.task) if args.task else TASKS
    data_tasks = tuple(args.data_task) if args.data_task else selected_tasks
    direct_tasks = frozenset(args.direct_task)
    if (not selected_tasks or len(set(selected_tasks)) != len(selected_tasks)
            or not data_tasks or len(set(data_tasks)) != len(data_tasks)
            or not set(data_tasks) <= set(selected_tasks)
            or not direct_tasks <= set(selected_tasks)
            or (args.train_task_rows_only and args.warm_route is None)
            or (args.train_task_rows_only and args.world_only)):
        raise ValueError("selected tasks must be unique; direct tasks must be selected")
    runtime_action_scale = 0.12 if args.target_mode == "stage_goal" else 1.0
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = json.loads(args.source.read_text())
    if (source.get("schema") != "sparseroute-wam.rlbench-point-route-teacher-recovery-trainonly.v2"
            or source.get("official_validation_used") is not False
            or source.get("sealed_test_used") is not False):
        raise ValueError("direct route requires split-safe teacher/recovery source")
    checkpoint = torch.load(args.adapter, map_location="cpu")
    vocabulary = list(checkpoint["tasks"])
    if not set(selected_tasks) <= set(vocabulary):
        raise ValueError("selected task absent from adapter vocabulary")
    if file_sha256(args.base_checkpoint) != checkpoint["base_checkpoint_sha256"]:
        raise ValueError("adapter/base mismatch")
    source_mass = {"original": args.original_mass, "teacher": args.teacher_mass,
                   "recovery": args.recovery_mass}
    if (min(source_mass.values()) < 0 or sum(source_mass.values()) <= 0
            or args.transition_sampling_boost < 1
            or args.near_contact_sampling_boost < 1
            or args.contact_landmark_loss_weight < 0
            or args.contact_attention_loss_weight < 0
            or args.completion_landmark_loss_weight < 0
            or args.completion_attention_loss_weight < 0
            or (args.contact_anchor and args.target_mode != "stage_goal")
            or (args.completion_anchor and args.target_mode != "stage_goal")
            or ((args.world_context_root is None) != (args.world_context_dim == 0))
            or (args.world_context_kind != "context" and args.world_context_root is None)
            or (args.world_only and (args.warm_route is None or args.world_context_dim == 0))
            or ((args.contact_landmark_loss_weight
                 or args.contact_attention_loss_weight
                 or args.completion_landmark_loss_weight
                 or args.completion_attention_loss_weight)
                and args.target_mode != "stage_goal")):
        raise ValueError("source masses must be nonnegative and nonzero")
    train = DirectRouteDataset(Path(source["data_root"]), Path(source["point_cache_root"]),
                               source, vocabulary, "train", args.target_mode,
                               args.world_context_root, args.world_context_dim,
                               data_tasks, direct_tasks, runtime_action_scale)
    val = DirectRouteDataset(Path(source["data_root"]), Path(source["point_cache_root"]),
                             source, vocabulary, "val", args.target_mode,
                             args.world_context_root, args.world_context_dim,
                             data_tasks, direct_tasks, runtime_action_scale)
    sampler = WeightedRandomSampler(train.sampling_weights(
        source_mass, args.transition_sampling_boost,
        args.near_contact_sampling_boost), len(train),
                                    replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)
    route = RLBenchPointRoute(8, len(vocabulary), rank=256, point_width=64,
                              queries=8, gripper_steps=1,
                              contact_anchor=args.contact_anchor,
                              completion_anchor=args.completion_anchor,
                              world_context_dim=args.world_context_dim)
    if args.warm_route is not None:
        warm_start(route, args.warm_route, vocabulary)
    if args.train_task_rows_only:
        row_names = {"task_embedding.weight", "task_queries", "task_up", "task_bias"}
        for name, parameter in route.named_parameters():
            parameter.requires_grad_(name in row_names)
    if args.world_only:
        for name, parameter in route.named_parameters():
            parameter.requires_grad_(name.startswith("world_context_"))
    route = route.to(device)
    optimizer = torch.optim.AdamW((p for p in route.parameters() if p.requires_grad),
                                   lr=args.learning_rate,
                                   weight_decay=0.0 if args.train_task_rows_only else 1e-5)
    target_mean = np.zeros((len(vocabulary), 6), np.float32)
    target_std = np.tile(train.normalizer, (len(vocabulary), 1))
    quantiles = (np.asarray(torch.load(args.warm_route, map_location="cpu")
                            ["target_abs_q995"], np.float32).copy()
                 if args.train_task_rows_only else
                 np.zeros((len(vocabulary), 6), np.float32))
    for task in data_tasks:
        arrays = []
        for _, _, actions, row_task, _ in train.episodes:
            if row_task == task:
                arrays.append(actions[:, :6])
        quantiles[vocabulary.index(task)] = np.maximum(
            np.quantile(np.abs(np.concatenate(arrays)), 0.995, axis=0),
            np.asarray([0.01, 0.01, 0.01, 0.03, 0.03, 0.03], np.float32),
        )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    iterator = iter(train_loader)
    history = []
    best = float("inf")
    base_sha = file_sha256(args.base_checkpoint)
    adapter_sha = file_sha256(args.adapter)
    for step in range(1, args.steps + 1):
        route.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        points = batch["points"].to(device)
        state = batch["state"].to(device)
        task_index = batch["task_index"].to(device)
        target = batch["target"].to(device)
        world_context = (batch["world_context"].to(device)
                         if "world_context" in batch else None)
        if (args.contact_landmark_loss_weight or args.contact_attention_loss_weight
                or args.completion_landmark_loss_weight
                or args.completion_attention_loss_weight):
            prediction, landmarks, attention = route(
                points, state, task_index, return_landmarks=True,
                world_context=world_context,
            )
            contact = batch["contact_delta"].to(device)
            distances = torch.cdist(contact.unsqueeze(1), points[:, :, :3]).flatten(1)
            nearest_distance, nearest_index = distances.min(dim=1)
            stage_mask = batch["stage_target"].to(device)
            contact_phase = torch.tensor(
                [phase == "contact" for phase in batch["phase"]],
                dtype=torch.bool, device=device,
            ) & stage_mask
            # A contact EE pose is not itself necessarily a visible surface.
            # Supervise attention only when a point lies within 6 cm, and only
            # while the action route is approaching that contact.
            visible = (nearest_distance < 0.12) & contact_phase
            landmark_error = F.smooth_l1_loss(
                landmarks[:, 0, :], contact, reduction="none"
            ).mean(dim=1)
            landmark_loss = (
                (landmark_error * visible.float()).sum()
                / visible.float().sum().clamp_min(1.0)
            )
            contact_region = (distances < 0.08).float()
            contact_region.scatter_(1, nearest_index.unsqueeze(1), 1.0)
            point_probability = (
                attention[:, 0, :] * contact_region
            ).sum(dim=1).clamp_min(1e-8)
            attention_loss = (
                (-point_probability.log() * visible.float()).sum()
                / visible.float().sum().clamp_min(1.0)
            )
            completion = batch["completion_delta"].to(device)
            completion_phase = (~contact_phase) & stage_mask
            completion_distances = torch.cdist(
                completion[:, None, :2], points[:, :, :2]
            ).flatten(1)
            completion_nearest, completion_index = completion_distances.min(dim=1)
            completion_visible = (completion_nearest < 0.12) & completion_phase
            completion_landmark_error = F.smooth_l1_loss(
                landmarks[:, 1, :2], completion[:, :2], reduction="none"
            ).mean(dim=1)
            completion_landmark_loss = (
                (completion_landmark_error * completion_visible.float()).sum()
                / completion_visible.float().sum().clamp_min(1.0)
            )
            # A destination is a visible region, not one arbitrary sampled
            # pixel.  Pool probability mass over a 4 cm XY neighborhood;
            # always include the nearest point for sparse point clouds.
            completion_region = (completion_distances < 0.08).float()
            completion_region.scatter_(1, completion_index[:, None], 1.0)
            completion_probability = (
                attention[:, 1, :] * completion_region
            ).sum(dim=1).clamp_min(1e-8)
            completion_attention_loss = (
                (-completion_probability.log() * completion_visible.float()).sum()
                / completion_visible.float().sum().clamp_min(1.0)
            )
        else:
            prediction = route(points, state, task_index,
                               world_context=world_context)
            landmark_loss = torch.zeros((), device=device)
            attention_loss = torch.zeros((), device=device)
            completion_landmark_loss = torch.zeros((), device=device)
            completion_attention_loss = torch.zeros((), device=device)
        pose_loss = F.smooth_l1_loss(prediction[:, :6], target[:, :6])
        transition = (target[:, 6] >= 0.5) != (state[:, 7] >= 0.5)
        grip_loss = F.binary_cross_entropy_with_logits(
            prediction[:, 6], target[:, 6], reduction="none"
        )
        grip_weight = torch.where(
            transition, torch.full_like(grip_loss, 12.0), torch.ones_like(grip_loss)
        )
        grip_loss = (grip_loss * grip_weight).mean()
        loss = (pose_loss + 0.15 * grip_loss
                + args.contact_landmark_loss_weight * landmark_loss
                + args.contact_attention_loss_weight * attention_loss
                + args.completion_landmark_loss_weight * completion_landmark_loss
                + args.completion_attention_loss_weight * completion_attention_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(route.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(route, val_loader, device, train.normalizer,
                               args.target_mode, data_tasks)
            metrics.update({"step": step, "train_pose_loss": float(pose_loss),
                            "train_grip_loss": float(grip_loss),
                            "train_landmark_loss": float(landmark_loss),
                            "train_attention_loss": float(attention_loss)})
            metrics["train_completion_landmark_loss"] = float(completion_landmark_loss)
            metrics["train_completion_attention_loss"] = float(completion_attention_loss)
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
            payload = {
                "schema": "sparseroute-wam.rlbench-point-route.v2",
                "source_split": "train", "validation_data_used": False,
                "test_data_used": False, "base_checkpoint_sha256": base_sha,
                "adapter_checkpoint_sha256": adapter_sha,
                "tasks": vocabulary, "enabled_tasks": list(selected_tasks),
                "state_dim": 8, "progress_condition": False,
                "task_reference_steps": None, "rank": 256,
                "point_width": 64, "queries": 8, "point_grid_size": 16,
                "horizon": 1, "gripper_steps": 1,
                "target_mean": target_mean.tolist(),
                "target_std": target_std.tolist(),
                "target_abs_q995": quantiles.tolist(),
                "route": {key: value.detach().cpu()
                          for key, value in route.state_dict().items()},
                "selected_parameter_count": route.selected_parameter_count(),
                "stored_parameter_count": sum(p.numel() for p in route.parameters()),
                "selection_metrics": metrics,
                "training_data_source": str(args.source.resolve()),
                "teacher_at_inference": False,
                "expert_recovery_at_inference": False,
                "route_objective": args.target_mode,
                "updated_task_rows": list(data_tasks) if args.train_task_rows_only else None,
                "direct_training_tasks": sorted(direct_tasks),
                "contact_anchor": args.contact_anchor,
                "completion_anchor": args.completion_anchor,
                "world_context_dim": args.world_context_dim,
                "world_context_kind": args.world_context_kind,
                "world_only_training": args.world_only,
                "world_context_source": (str(args.world_context_root.resolve())
                                         if args.world_context_root else None),
                "runtime_action_scale_recommendation": (
                    runtime_action_scale
                ),
                "contact_landmark_loss_weight": args.contact_landmark_loss_weight,
                "contact_attention_loss_weight": args.contact_attention_loss_weight,
                "completion_landmark_loss_weight": args.completion_landmark_loss_weight,
                "completion_attention_loss_weight": args.completion_attention_loss_weight,
                "sampling_mass": source_mass,
                "transition_sampling_boost": args.transition_sampling_boost,
                "near_contact_sampling_boost": args.near_contact_sampling_boost,
            }
            torch.save(payload, output / f"route_step{step:06d}.pt")
            if metrics["selection_score"] < best:
                best = metrics["selection_score"]
                torch.save(payload, output / "route_best.pt")
    summary = {"schema": "sparseroute-wam.rlbench-direct-point-route-training.v1",
               "enabled_tasks": list(selected_tasks),
               "data_tasks": list(data_tasks),
               "updated_task_rows": list(data_tasks) if args.train_task_rows_only else None,
               "direct_training_tasks": sorted(direct_tasks),
               "train_windows": len(train), "val_windows": len(val),
               "source_counts": dict(Counter(kind for _, _, _, kind in train.samples)),
               "sampling_mass": source_mass,
               "route_objective": args.target_mode,
               "contact_anchor": args.contact_anchor,
               "completion_anchor": args.completion_anchor,
               "world_context_dim": args.world_context_dim,
               "world_context_kind": args.world_context_kind,
               "world_only_training": args.world_only,
               "contact_landmark_loss_weight": args.contact_landmark_loss_weight,
               "contact_attention_loss_weight": args.contact_attention_loss_weight,
               "completion_landmark_loss_weight": args.completion_landmark_loss_weight,
               "completion_attention_loss_weight": args.completion_attention_loss_weight,
               "transition_sampling_boost": args.transition_sampling_boost,
               "near_contact_sampling_boost": args.near_contact_sampling_boost,
               "best_selection_score": best, "history": history,
               "official_validation_used": False, "sealed_test_used": False}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
