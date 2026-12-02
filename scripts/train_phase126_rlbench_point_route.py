#!/usr/bin/env python3
"""Train a compact metric PointRoute on Phase125 train-only RGB-D demos."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sparseroute_wam.models.rlbench_keypose_route import (
    RLBenchPointRoute, build_point_route_features,
)
from train_phase121_rlbench_spatial_keypose_route import relative_axis_angle
from train_eiwam_arx5 import file_sha256, load_torch


def minimum_supervised_timestep(path: Path) -> int:
    """Skip behavior-policy prefixes; train only expert continuation after handoff."""
    if path.is_symlink():
        return 0
    with np.load(path, allow_pickle=False) as metadata:
        return int(metadata["min_training_timestep"]) if "min_training_timestep" in metadata else 0


def pointcloud_from_depth(
    depth: np.ndarray, extrinsics: np.ndarray, intrinsics: np.ndarray
) -> np.ndarray:
    """Match PyRep's metric depth-to-world conversion without importing PyRep."""
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    y = np.tile(np.arange(height, dtype=np.float32)[:, None], (1, width))
    pixels = np.stack((x * depth, y * depth, depth), axis=-1)
    camera_center = np.asarray(extrinsics[:3, 3], np.float32).reshape(3, 1)
    inverse_rotation = np.asarray(extrinsics[:3, :3], np.float32).T
    world_to_camera = np.concatenate(
        (inverse_rotation, -inverse_rotation @ camera_center), axis=1
    )
    projection = np.asarray(intrinsics, np.float32) @ world_to_camera
    homogeneous = np.eye(4, dtype=np.float32)
    homogeneous[:3] = projection
    inverse_projection = np.linalg.inv(homogeneous)[:3]
    pixels_h = np.concatenate(
        (pixels, np.ones((height, width, 1), np.float32)), axis=-1
    )
    return (pixels_h.reshape(-1, 4) @ inverse_projection.T).reshape(height, width, 3)


class PointRouteDataset(Dataset):
    def __init__(
        self, root: Path, vocabulary: list[str], tasks: list[str],
        episode_start: int, episode_end: int, horizon: int,
        target_mean: np.ndarray, target_std: np.ndarray, grid_size: int,
        point_cache_root: Optional[Path] = None,
        progress_condition: bool = False,
    ) -> None:
        self.root = root.resolve(); self.vocabulary = vocabulary
        self.task_to_index = {name: i for i, name in enumerate(vocabulary)}
        self.horizon = int(horizon); self.mean = target_mean; self.std = target_std
        self.grid_size = int(grid_size); self.files: list[Path] = []; self.samples = []
        self.point_cache_root = None if point_cache_root is None else point_cache_root.resolve()
        self.progress_condition = bool(progress_condition)
        for task in tasks:
            paths = sorted(
                self.root.glob(f"{task}/variation*/episode*.npz"),
                key=lambda p: int(p.stem[len("episode"):]),
            )
            selected = [
                p for p in paths
                if episode_start <= int(p.stem[len("episode"):]) < episode_end
            ]
            for path in selected:
                file_index = len(self.files); self.files.append(path)
                if self.point_cache_root is not None:
                    relative = path.relative_to(self.root)
                    states_path = self.point_cache_root / relative.with_suffix(".states.npy")
                    frames = len(np.load(states_path, mmap_mode="r"))
                else:
                    with np.load(path, allow_pickle=False) as data:
                        frames = len(data["ee_pose"])
                self.samples.extend(
                    (file_index, timestep, self.task_to_index[task], task)
                    for timestep in range(minimum_supervised_timestep(path),
                                          max(0, frames - self.horizon))
                )
        if not self.samples:
            raise RuntimeError("PointRoute dataset has no samples")
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.samples)

    def sampling_weights(
        self, motion_balanced: bool = False, motion_boost: float = 3.0,
        transition_boost: float = 6.0,
    ) -> torch.Tensor:
        counts = {}
        for _, _, task_index, _ in self.samples:
            counts[task_index] = counts.get(task_index, 0) + 1
        base = np.asarray(
            [1.0 / counts[task_index] for _, _, task_index, _ in self.samples],
            dtype=np.float64,
        )
        if not motion_balanced:
            return torch.from_numpy(base)
        motion = np.zeros(len(self.samples), dtype=np.float32)
        transition = np.zeros(len(self.samples), dtype=np.float32)
        by_task: dict[int, list[int]] = {}
        for index, (file_index, timestep, task_index, _) in enumerate(self.samples):
            episode = self._episode(file_index)
            states = episode["states"] if "states" in episode else np.concatenate(
                (episode["ee_pose"], episode["gripper"][:, None]), axis=1,
            )
            current = np.asarray(states[timestep, :7], dtype=np.float32)
            future = np.asarray(states[timestep + self.horizon, :7], dtype=np.float32)
            rotation = relative_axis_angle(current[3:7], future[3:7])
            motion[index] = float(np.linalg.norm(future[:3] - current[:3])) + 0.02 * float(np.linalg.norm(rotation))
            current_gripper = bool(float(states[timestep, 7]) >= 0.5)
            future_gripper = np.asarray(states[timestep + 1:timestep + self.horizon + 1, 7]) >= 0.5
            transition[index] = float(np.any(future_gripper != current_gripper))
            by_task.setdefault(task_index, []).append(index)
        normalized = np.zeros_like(motion)
        for indices in by_task.values():
            values = motion[indices]
            scale = max(float(np.quantile(values, 0.75)), 1e-4)
            normalized[indices] = np.clip(values / scale, 0.0, 2.0)
        balanced = base * (
            1.0 + float(motion_boost) * normalized.astype(np.float64)
            + float(transition_boost) * transition.astype(np.float64)
        )
        return torch.from_numpy(balanced)

    def _episode(self, file_index: int) -> dict[str, np.ndarray]:
        cached = self._cache.pop(file_index, None)
        if cached is None:
            if self.point_cache_root is not None:
                relative = self.files[file_index].relative_to(self.root)
                cached = {
                    "points": np.load(
                        self.point_cache_root / relative.with_suffix(".points.npy"),
                        mmap_mode="r",
                    ),
                    "states": np.load(
                        self.point_cache_root / relative.with_suffix(".states.npy"),
                        mmap_mode="r",
                    ),
                }
            else:
                with np.load(self.files[file_index], allow_pickle=False) as data:
                    cached = {key: np.array(data[key]) for key in data.files if key != "metadata"}
        self._cache[file_index] = cached
        while len(self._cache) > 4:
            self._cache.popitem(last=False)
        return cached

    def __getitem__(self, index: int) -> dict:
        file_index, timestep, task_index, task = self.samples[index]
        episode = self._episode(file_index)
        if "points" in episode:
            states = episode["states"]
            current = np.asarray(states[timestep, :7], dtype=np.float32)
            target_index = min(timestep + self.horizon, len(states) - 1)
            target_pose = np.asarray(states[target_index, :7], dtype=np.float32)
            current_gripper = float(states[timestep, 7])
            gripper_sequence = np.asarray(
                states[timestep + 1 : timestep + self.horizon + 1, 7],
                dtype=np.float32,
            )
            points = np.asarray(episode["points"][timestep], dtype=np.float32)
        else:
            current = episode["ee_pose"][timestep].astype(np.float32)
            target_index = min(timestep + self.horizon, len(episode["ee_pose"]) - 1)
            target_pose = episode["ee_pose"][target_index].astype(np.float32)
            current_gripper = float(episode["gripper"][timestep])
            gripper_sequence = np.asarray(
                episode["gripper"][timestep + 1 : timestep + self.horizon + 1],
                dtype=np.float32,
            )
        if gripper_sequence.shape != (self.horizon,):
            raise RuntimeError("PointRoute gripper supervision is shorter than its horizon")
        target = np.zeros(6 + self.horizon, np.float32)
        target[:3] = target_pose[:3] - current[:3]
        target[3:6] = relative_axis_angle(current[3:7], target_pose[3:7])
        target[6:] = (gripper_sequence >= 0.5).astype(np.float32)
        normalized = target.copy()
        normalized[:6] = (normalized[:6] - self.mean[task_index]) / self.std[task_index]
        if "points" not in episode:
            front_points = pointcloud_from_depth(
                episode["front_depth"][timestep], episode["front_extrinsics"][timestep],
                episode["front_intrinsics"][timestep],
            )
            wrist_points = pointcloud_from_depth(
                episode["wrist_depth"][timestep], episode["wrist_extrinsics"][timestep],
                episode["wrist_intrinsics"][timestep],
            )
            points = build_point_route_features(
                episode["front_rgb"][timestep], episode["wrist_rgb"][timestep],
                front_points, wrist_points, current[:3], self.grid_size,
            )
        state_values = [*current, current_gripper]
        if self.progress_condition:
            # Normalized demonstration phase disambiguates visually similar
            # approach/contact/retreat states without adding another backbone.
            frame_count = len(episode["states"] if "points" in episode else episode["ee_pose"])
            state_values.append(float(timestep) / float(max(1, frame_count - 1)))
        state = np.asarray(state_values, dtype=np.float32)
        return {
            "points": torch.from_numpy(points), "state": torch.from_numpy(state),
            "target": torch.from_numpy(normalized),
            "task_index": torch.tensor(task_index), "task": task,
        }


def compute_target_statistics(
    root: Path, vocabulary: list[str], tasks: list[str], episode_end: int, horizon: int,
    point_cache_root: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = [[] for _ in vocabulary]; task_to_index = {t: i for i, t in enumerate(vocabulary)}
    for task in tasks:
        for path in root.glob(f"{task}/variation*/episode*.npz"):
            episode = int(path.stem[len("episode"):])
            if episode >= episode_end:
                continue
            if point_cache_root is not None:
                relative=path.relative_to(root)
                states=np.load(point_cache_root/relative.with_suffix(".states.npy"),mmap_mode="r")
                poses=np.asarray(states[:,:7],np.float32)
            else:
                with np.load(path, allow_pickle=False) as data:
                    poses=np.asarray(data["ee_pose"],np.float32)
            if len(poses):
                for t in range(minimum_supervised_timestep(path),
                               max(0,len(poses)-horizon)):
                    future=poses[t+horizon]; row=np.zeros(6,np.float32)
                    row[:3]=future[:3]-poses[t,:3]
                    row[3:]=relative_axis_angle(poses[t,3:7],future[3:7])
                    values[task_to_index[task]].append(row)
    mean=np.zeros((len(vocabulary),6),np.float32); std=np.ones_like(mean); q995=np.ones_like(mean)
    floor=np.asarray([0.001,0.001,0.001,0.005,0.005,0.005],np.float32)
    for i,rows in enumerate(values):
        if rows:
            array=np.stack(rows); mean[i]=array.mean(0); std[i]=np.maximum(array.std(0),floor)
            q995[i]=np.maximum(np.quantile(np.abs(array),.995,axis=0),floor)
    return mean,std,q995


def compute_task_reference_steps(
    root: Path, tasks: list[str], episode_end: int,
    point_cache_root: Optional[Path] = None,
) -> dict[str, float]:
    references = {}
    for task in tasks:
        lengths = []
        for path in root.glob(f"{task}/variation*/episode*.npz"):
            if int(path.stem[len("episode"):]) >= episode_end:
                continue
            if point_cache_root is None:
                with np.load(path, allow_pickle=False) as data:
                    lengths.append(len(data["ee_pose"]))
            else:
                relative = path.relative_to(root)
                lengths.append(len(np.load(
                    point_cache_root / relative.with_suffix(".states.npy"),
                    mmap_mode="r",
                )))
        if not lengths:
            raise RuntimeError(f"no reference episodes for {task}")
        references[task] = float(np.median(np.asarray(lengths, dtype=np.float32)))
    return references


@torch.no_grad()
def evaluate(route, loader, device, mean, std):
    route.eval(); per={}
    for raw in loader:
        points=raw["points"].to(device); state=raw["state"].to(device); ti=raw["task_index"].to(device).long()
        output=route(points,state,ti); prediction=output[:,:6]*std[ti]+mean[ti]; target=raw["target"].to(device)[:,:6]*std[ti]+mean[ti]
        grip=(torch.sigmoid(output[:,6:])>=.5); expected=raw["target"][:,6:].to(device)>=.5
        current_grip=state[:,7:8]>=.5
        for i,task in enumerate(raw["task"]):
            row=per.setdefault(str(task),{"translation":[],"rotation":[],"gripper":[],"gripper_exact":[],"gripper_transition":[]})
            row["translation"].append(float(torch.linalg.vector_norm(prediction[i,:3]-target[i,:3])))
            row["rotation"].append(float(torch.linalg.vector_norm(prediction[i,3:]-target[i,3:])))
            correct=(grip[i]==expected[i])
            row["gripper"].extend(correct.float().cpu().tolist())
            row["gripper_exact"].append(float(torch.all(correct)))
            transition=(expected[i]!=current_grip[i,0])
            row["gripper_transition"].extend(correct[transition].float().cpu().tolist())
    detail={task:{"translation_mae_m":float(np.mean(v["translation"])),"rotation_axis_angle_mae_rad":float(np.mean(v["rotation"])),"gripper_accuracy":float(np.mean(v["gripper"])),"gripper_sequence_exact_accuracy":float(np.mean(v["gripper_exact"])),"gripper_transition_accuracy":float(np.mean(v["gripper_transition"])) if v["gripper_transition"] else 0.0,"gripper_transition_labels":len(v["gripper_transition"]),"samples":len(v["translation"])} for task,v in sorted(per.items())}
    mt=float(np.mean([v["translation_mae_m"] for v in detail.values()])); mr=float(np.mean([v["rotation_axis_angle_mae_rad"] for v in detail.values()])); mg=float(np.mean([v["gripper_accuracy"] for v in detail.values()])); mgt=float(np.mean([v["gripper_transition_accuracy"] for v in detail.values()]))
    return {"per_task":detail,"macro_translation_mae_m":mt,"macro_rotation_axis_angle_mae_rad":mr,"macro_gripper_accuracy":mg,"macro_gripper_transition_accuracy":mgt,"selection_score":mt+.1*mr+.01*(1-mg)+.04*(1-mgt)}


def warm_start_point_route(
    route, path: Path, vocabulary: list[str], tasks: list[str],
    allow_new_task_rows: bool = False,
) -> str:
    checkpoint=load_torch(path)
    if checkpoint.get("schema") not in {
        "sparseroute-wam.rlbench-point-route.v1",
        "sparseroute-wam.rlbench-point-route.v2",
        "sparseroute-wam.rlbench-point-route.v3",
    }: raise ValueError("PointRoute warm start requires a v1/v2/v3 PointRoute checkpoint")
    if tuple(checkpoint.get("tasks",()))!=tuple(vocabulary): raise ValueError("PointRoute warm-start vocabulary mismatch")
    source_enabled=set(checkpoint.get("enabled_tasks",()))
    new_tasks=set(tasks)-source_enabled
    if new_tasks and not allow_new_task_rows:
        raise ValueError(
            f"PointRoute warm start is missing enabled tasks: {sorted(new_tasks)}"
        )
    if int(checkpoint["rank"])!=route.rank or int(checkpoint["point_width"])!=route.point_width or int(checkpoint["queries"])!=route.queries: raise ValueError("PointRoute warm-start architecture mismatch")
    source=checkpoint["route"]; destination=route.state_dict()
    if set(source)!=set(destination): raise ValueError("PointRoute warm-start state keys mismatch")
    task_row_keys={"task_embedding.weight","task_queries","task_up","task_bias"}
    source_rows=[vocabulary.index(task) for task in source_enabled]
    for key,target in destination.items():
        value=source[key]
        if new_tasks and key in task_row_keys:
            if value.shape[0]!=target.shape[0]:
                raise ValueError(
                    f"PointRoute warm-start task-row mismatch for {key}: "
                    f"{tuple(value.shape)} -> {tuple(target.shape)}"
                )
            if tuple(value.shape[1:])==tuple(target.shape[1:]):
                for row in source_rows:
                    target[row].copy_(value[row])
            elif key in {"task_up","task_bias"} and value.shape[-1]>=7 and target.shape[-1]>value.shape[-1]:
                for row in source_rows:
                    target[row,...,:6].copy_(value[row,...,:6])
                    target[row,...,6:].copy_(
                        value[row,...,6:7].expand_as(target[row,...,6:])
                    )
            else:
                raise ValueError(
                    f"PointRoute warm-start tensor mismatch for {key}: "
                    f"{tuple(value.shape)} -> {tuple(target.shape)}"
                )
        elif tuple(value.shape)==tuple(target.shape):
            target.copy_(value)
        elif key in {"task_up","task_bias"} and value.shape[-1]>=7 and target.shape[-1]>value.shape[-1]:
            target[..., :6].copy_(value[..., :6])
            target[..., 6:].copy_(value[..., 6:7].expand_as(target[..., 6:]))
        else:
            raise ValueError(f"PointRoute warm-start tensor mismatch for {key}: {tuple(value.shape)} -> {tuple(target.shape)}")
    route.load_state_dict(destination,strict=True)
    return str(checkpoint["schema"])


def scale_warm_pose_gradients(route, scale: float) -> None:
    """Keep the mature v1 geometry slow while the new gripper head learns fast."""
    for name,parameter in route.named_parameters():
        if parameter.grad is None: continue
        if name=="task_up": parameter.grad[..., :6].mul_(scale)
        elif name=="task_bias": parameter.grad[..., :6].mul_(scale)
        else: parameter.grad.mul_(scale)


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--manifest",type=Path,required=True); p.add_argument("--data-root",type=Path,required=True); p.add_argument("--point-cache-root",type=Path,default=None); p.add_argument("--base-checkpoint",type=Path,required=True); p.add_argument("--adapter-checkpoint",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--tasks",nargs="+",required=True)
    p.add_argument("--train-episodes",type=int,default=16); p.add_argument("--total-episodes",type=int,default=20); p.add_argument("--horizon",type=int,default=4); p.add_argument("--grid-size",type=int,default=16); p.add_argument("--rank",type=int,default=256); p.add_argument("--point-width",type=int,default=64); p.add_argument("--queries",type=int,default=8); p.add_argument("--steps",type=int,default=6000); p.add_argument("--batch-size",type=int,default=128); p.add_argument("--workers",type=int,default=8); p.add_argument("--eval-every",type=int,default=200); p.add_argument("--learning-rate",type=float,default=2e-4); p.add_argument("--gripper-transition-weight",type=float,default=20.0); p.add_argument("--motion-balanced-sampling",action="store_true"); p.add_argument("--motion-sampling-boost",type=float,default=3.0); p.add_argument("--transition-sampling-boost",type=float,default=6.0); p.add_argument("--init-route-checkpoint",type=Path,default=None); p.add_argument("--allow-new-task-rows",action="store_true"); p.add_argument("--warm-pose-gradient-scale",type=float,default=1.0); p.add_argument("--progress-condition",action="store_true"); p.add_argument("--seed",type=int,default=20261756)
    p.add_argument("--teacher-sample-boost",type=float,default=1.0)
    p.add_argument("--recovery-sample-boost",type=float,default=1.0)
    p.add_argument("--save-eval-checkpoints",action="store_true")
    return p.parse_args()


def main():
    args=parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4); torch.set_num_interop_threads(1); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest=json.loads(args.manifest.read_text()); vocabulary=[
        str(x["task"] if isinstance(x, dict) else x) for x in manifest["tasks"]
    ]
    unknown=set(args.tasks)-set(vocabulary)
    if unknown: raise ValueError(f"unknown tasks: {sorted(unknown)}")
    if args.gripper_transition_weight < 1.0: raise ValueError("gripper transition weight must be at least one")
    if min(args.motion_sampling_boost,args.transition_sampling_boost)<0.0: raise ValueError("sampling boosts must be non-negative")
    if min(args.teacher_sample_boost,args.recovery_sample_boost)<1.0:
        raise ValueError("teacher and recovery sample boosts must be >=1")
    if not 0.0<=args.warm_pose_gradient_scale<=1.0: raise ValueError("warm pose gradient scale must be in [0,1]")
    if args.init_route_checkpoint is None and args.warm_pose_gradient_scale!=1.0: raise ValueError("warm pose gradient scaling requires an initialization checkpoint")
    adapter=load_torch(args.adapter_checkpoint)
    if adapter.get("schema")!="sparseroute-wam.ei-rlbench-adapter.v1": raise ValueError("unsupported adapter")
    if adapter.get("base_checkpoint_sha256")!=file_sha256(args.base_checkpoint): raise ValueError("adapter/base mismatch")
    mean_np,std_np,q995=compute_target_statistics(args.data_root,vocabulary,args.tasks,args.train_episodes,args.horizon,args.point_cache_root)
    task_reference_steps=compute_task_reference_steps(args.data_root,args.tasks,args.train_episodes,args.point_cache_root) if args.progress_condition else None
    train=PointRouteDataset(args.data_root,vocabulary,args.tasks,0,args.train_episodes,args.horizon,mean_np,std_np,args.grid_size,args.point_cache_root,args.progress_condition)
    val=PointRouteDataset(args.data_root,vocabulary,args.tasks,args.train_episodes,args.total_episodes,args.horizon,mean_np,std_np,args.grid_size,args.point_cache_root,args.progress_condition)
    weights=train.sampling_weights(args.motion_balanced_sampling,args.motion_sampling_boost,args.transition_sampling_boost)
    if args.teacher_sample_boost>1.0 or args.recovery_sample_boost>1.0:
        source=json.loads((args.data_root.parent/"source.json").read_text())
        if (source.get("schema") not in {
                    "sparseroute-wam.rlbench-point-route-teacher-trainonly.v1",
                    "sparseroute-wam.rlbench-point-route-teacher-recovery-trainonly.v2",
                }
                or source.get("official_validation_used") is not False
                or source.get("sealed_test_used") is not False):
            raise ValueError("contextual boosting requires a verified train-only source map")
        teacher_keys={(row["task"],int(row["new_index"])) for row in source["mappings"]
                      if row.get("kind")=="successful_trainonly_teacher_rollout"}
        recovery_keys={(row["task"],int(row["new_index"])) for row in source["mappings"]
                       if row.get("kind")=="successful_trainonly_onpolicy_expert_recovery"}
        if args.teacher_sample_boost>1.0 and not teacher_keys:
            raise ValueError("teacher boost requested without teacher rows")
        if args.recovery_sample_boost>1.0 and not recovery_keys:
            raise ValueError("recovery boost requested without recovery rows")
        if any(index>=args.train_episodes for _,index in teacher_keys | recovery_keys):
            raise ValueError("teacher rows are missing or outside optimization split")
        weights*=torch.tensor([
            args.teacher_sample_boost if (
                task,int(train.files[file_index].stem[len("episode"):])) in teacher_keys
            else args.recovery_sample_boost if (
                task,int(train.files[file_index].stem[len("episode"):])) in recovery_keys
            else 1.0
            for file_index,_,_,task in train.samples
        ],dtype=torch.double)
    sampler=WeightedRandomSampler(weights,len(train),replacement=True,generator=torch.Generator().manual_seed(args.seed))
    train_loader=DataLoader(train,batch_size=args.batch_size,sampler=sampler,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    state_dim=9 if args.progress_condition else 8
    route=RLBenchPointRoute(state_dim,len(vocabulary),args.rank,args.point_width,args.queries,gripper_steps=args.horizon)
    initialization_schema=None
    if args.init_route_checkpoint is not None: initialization_schema=warm_start_point_route(route,args.init_route_checkpoint,vocabulary,args.tasks,args.allow_new_task_rows)
    route=route.to(device); optimizer=torch.optim.AdamW(route.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    mean=torch.from_numpy(mean_np).to(device); std=torch.from_numpy(std_np).to(device); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    iterator=iter(train_loader); best=float("inf"); best_metrics=None; history=[]; started=time.monotonic()
    for step in range(1,args.steps+1):
        try: raw=next(iterator)
        except StopIteration: iterator=iter(train_loader); raw=next(iterator)
        points=raw["points"].to(device); state=raw["state"].to(device); ti=raw["task_index"].to(device).long(); target=raw["target"].to(device)
        output=route(points,state,ti)
        pose_loss=F.smooth_l1_loss(output[:,:6],target[:,:6])
        current_grip=(state[:,7:8]>=.5)
        transition=(target[:,6:]>=.5)!=current_grip
        grip_weights=torch.where(transition,args.gripper_transition_weight,1.0)
        grip_raw=F.binary_cross_entropy_with_logits(output[:,6:],target[:,6:],reduction="none")
        grip_loss=(grip_raw*grip_weights).sum()/grip_weights.sum()
        loss=pose_loss+.2*grip_loss
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if initialization_schema is not None and args.warm_pose_gradient_scale<1.0: scale_warm_pose_gradients(route,args.warm_pose_gradient_scale)
        torch.nn.utils.clip_grad_norm_(route.parameters(),1.0); optimizer.step()
        if step==1 or step%args.eval_every==0 or step==args.steps:
            metrics=evaluate(route,val_loader,device,mean,std); metrics.update({"step":step,"train_loss":float(loss)}); history.append(metrics); print(json.dumps({k:v for k,v in metrics.items() if k!="per_task"}),flush=True)
            if args.save_eval_checkpoints:
                snapshot={
                    "schema":"sparseroute-wam.rlbench-point-route.v3" if args.progress_condition else "sparseroute-wam.rlbench-point-route.v2",
                    "source_split":"train", "validation_data_used":False, "test_data_used":False,
                    "base_checkpoint_sha256":file_sha256(args.base_checkpoint),
                    "adapter_checkpoint_sha256":file_sha256(args.adapter_checkpoint),
                    "tasks":vocabulary, "enabled_tasks":list(args.tasks), "state_dim":state_dim,
                    "progress_condition":args.progress_condition,
                    "task_reference_steps":task_reference_steps, "rank":args.rank,
                    "point_width":args.point_width, "queries":args.queries,
                    "point_grid_size":args.grid_size, "horizon":args.horizon,
                    "gripper_steps":args.horizon,
                    "gripper_transition_weight":args.gripper_transition_weight,
                    "teacher_sample_boost":args.teacher_sample_boost,
                    "recovery_sample_boost":args.recovery_sample_boost,
                    "target_mean":mean_np.tolist(), "target_std":std_np.tolist(),
                    "target_abs_q995":q995.tolist(),
                    "route":{k:v.detach().cpu() for k,v in route.state_dict().items()},
                    "selection_metrics":metrics,
                }
                torch.save(snapshot,out/f"route_step{step:06d}.pt")
            if metrics["selection_score"]<best:
                best=float(metrics["selection_score"]); best_metrics=metrics; temporary=out/"route_best.pt.tmp"
                torch.save({"schema":"sparseroute-wam.rlbench-point-route.v3" if args.progress_condition else "sparseroute-wam.rlbench-point-route.v2","source_split":"train","validation_data_used":False,"test_data_used":False,"base_checkpoint_sha256":file_sha256(args.base_checkpoint),"adapter_checkpoint_sha256":file_sha256(args.adapter_checkpoint),"tasks":vocabulary,"enabled_tasks":list(args.tasks),"state_dim":state_dim,"progress_condition":args.progress_condition,"task_reference_steps":task_reference_steps,"sampling_strategy":"task_motion_transition_balanced" if args.motion_balanced_sampling else "task_balanced","motion_sampling_boost":args.motion_sampling_boost,"transition_sampling_boost":args.transition_sampling_boost,"rank":args.rank,"point_width":args.point_width,"queries":args.queries,"point_grid_size":args.grid_size,"horizon":args.horizon,"gripper_steps":args.horizon,"gripper_transition_weight":args.gripper_transition_weight,"warm_started":initialization_schema is not None,"initialization_schema":initialization_schema,"warm_pose_gradient_scale":args.warm_pose_gradient_scale,"target_mean":mean_np.tolist(),"target_std":std_np.tolist(),"target_abs_q995":q995.tolist(),"route":{k:v.detach().cpu() for k,v in route.state_dict().items()},"selected_parameter_count":route.selected_parameter_count(),"stored_parameter_count":sum(p.numel() for p in route.parameters()),"selection_metrics":metrics},temporary); os.replace(temporary,out/"route_best.pt")
    wall=time.monotonic()-started; summary={"schema":"sparseroute-wam.phase126-point-route-training.v4","state_dim":state_dim,"progress_condition":args.progress_condition,"task_reference_steps":task_reference_steps,"sampling_strategy":"task_motion_transition_balanced" if args.motion_balanced_sampling else "task_balanced","motion_sampling_boost":args.motion_sampling_boost,"transition_sampling_boost":args.transition_sampling_boost,"gripper_steps":args.horizon,"gripper_transition_weight":args.gripper_transition_weight,"warm_started":initialization_schema is not None,"initialization_schema":initialization_schema,"warm_pose_gradient_scale":args.warm_pose_gradient_scale,"wall_seconds":wall,"best_selection_score":best,"best_metrics":best_metrics,"history":history,"selected_parameter_count":route.selected_parameter_count(),"stored_parameter_count":sum(p.numel() for p in route.parameters()),"validation_data_used":False,"test_data_used":False}
    temporary=out/"summary.json.tmp"; temporary.write_text(json.dumps(summary,indent=2)+"\n"); os.replace(temporary,out/"summary.json")


if __name__=="__main__": main()
