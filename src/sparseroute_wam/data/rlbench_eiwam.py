"""Windowed RLBench data for the isolated EI-WAM branch."""

from __future__ import annotations

import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class RLBenchNormalizer:
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if len(self.action_mean) != 7 or len(self.action_std) != 7:
            raise ValueError("RLBench EI-WAM action statistics must be 7D")
        if len(self.state_mean) != 8 or len(self.state_std) != 8:
            raise ValueError("RLBench Panda state statistics must be 8D")
        values = (*self.action_mean, *self.action_std, *self.state_mean, *self.state_std)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("RLBench normalization statistics must be finite")
        if any(value <= self.epsilon for value in (*self.action_std, *self.state_std)):
            raise ValueError("RLBench standard deviations must be positive")
        if abs(self.action_mean[6]) > self.epsilon or abs(self.action_std[6] - 1.0) > self.epsilon:
            raise ValueError("discrete gripper must remain unnormalized (mean=0,std=1)")

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RLBenchNormalizer":
        return cls(
            action_mean=tuple(float(x) for x in value["action_mean"]),
            action_std=tuple(float(x) for x in value["action_std"]),
            state_mean=tuple(float(x) for x in value["state_mean"]),
            state_std=tuple(float(x) for x in value["state_std"]),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "action_mean": list(self.action_mean),
            "action_std": list(self.action_std),
            "state_mean": list(self.state_mean),
            "state_std": list(self.state_std),
        }

    def normalize_actions(self, value: np.ndarray) -> np.ndarray:
        return (value - np.asarray(self.action_mean, np.float32)) / np.asarray(
            self.action_std, np.float32
        )

    def denormalize_actions(self, value: np.ndarray) -> np.ndarray:
        return value * np.asarray(self.action_std, np.float32) + np.asarray(
            self.action_mean, np.float32
        )

    def normalize_states(self, value: np.ndarray) -> np.ndarray:
        return (value - np.asarray(self.state_mean, np.float32)) / np.asarray(
            self.state_std, np.float32
        )


@dataclass(frozen=True)
class RLBenchEpisode:
    task: str
    task_index: int
    path: Path
    variation: int
    episode_index: int
    frames: int
    min_training_timestep: int = 0


@dataclass(frozen=True)
class RLBenchWindow:
    episode_index: int
    timestep: int


class RLBenchEIWAMDataset(Dataset):
    """Episode-disjoint temporal windows from formal latent-action conversions."""

    def __init__(
        self,
        episodes: list[RLBenchEpisode],
        *,
        normalizer: RLBenchNormalizer,
        context_frames: int = 5,
        horizon: int = 8,
        frame_interval: int = 2,
        window_stride: int = 4,
        image_size: int = 64,
        feature_cache_root: str | Path | None = None,
        spatial_cache_root: str | Path | None = None,
        spatial_grid_size: int = 0,
        highres_spatial_cache_root: str | Path | None = None,
        highres_query_grid_size: int = 0,
        state_representation: str = "joint_gripper",
        persistent_initial_frame: bool = False,
        max_cached_episodes: int = 32,
        max_windows: int | None = None,
    ) -> None:
        if not episodes:
            raise ValueError("at least one RLBench episode is required")
        if min(context_frames, horizon, frame_interval, window_stride) < 1:
            raise ValueError("temporal configuration must be positive")
        self.episodes = tuple(episodes)
        self.normalizer = normalizer
        self.context_frames = int(context_frames)
        self.horizon = int(horizon)
        self.frame_interval = int(frame_interval)
        self.window_stride = int(window_stride)
        self.image_size = int(image_size)
        self.feature_cache_root = (
            None if feature_cache_root is None else Path(feature_cache_root).resolve()
        )
        self.spatial_cache_root = (
            None if spatial_cache_root is None else Path(spatial_cache_root).resolve()
        )
        self.spatial_grid_size = int(spatial_grid_size)
        self.highres_spatial_cache_root = (
            None if highres_spatial_cache_root is None
            else Path(highres_spatial_cache_root).resolve()
        )
        self.highres_query_grid_size = int(highres_query_grid_size)
        if state_representation not in {"joint_gripper", "ee_pose_gripper"}:
            raise ValueError(f"unsupported RLBench state representation: {state_representation}")
        self.state_representation = state_representation
        self.persistent_initial_frame = bool(persistent_initial_frame)
        self.max_cached_episodes = int(max_cached_episodes)
        if self.max_cached_episodes < 1:
            raise ValueError("max_cached_episodes must be positive")
        if (self.spatial_cache_root is None) != (self.spatial_grid_size == 0):
            raise ValueError("spatial cache root and positive spatial grid size must be configured together")
        if (self.highres_spatial_cache_root is None) != (self.highres_query_grid_size == 0):
            raise ValueError("high-resolution cache root and grid size must be configured together")
        self._array_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # np.load(..., mmap_mode="r") keeps one file descriptor open for every
        # retained memmap. Formal MT15 has 1,500 episodes, so an unbounded cache
        # exhausts the default 1,024 descriptor limit in every DataLoader
        # worker. Bound both mmap caches and close evicted mappings explicitly.
        self._feature_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._spatial_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._highres_spatial_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.windows: list[RLBenchWindow] = []
        self._build_index(max_windows)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str,
        tasks: list[str] | tuple[str, ...] | None = None,
        **kwargs,
    ) -> "RLBenchEIWAMDataset":
        payload = json.loads(Path(manifest_path).read_text())
        if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
            raise ValueError("unsupported RLBench EI-WAM manifest schema")
        task_vocabulary = tuple(payload["tasks"])
        selected_tasks = set(task_vocabulary if tasks is None else tasks)
        unknown = selected_tasks - set(task_vocabulary)
        if unknown:
            raise ValueError(f"tasks are absent from RLBench manifest: {sorted(unknown)}")
        root = Path(payload["converted_root"]).resolve()
        def variation_of(item: Mapping[str, object]) -> int:
            if "variation" in item:
                return int(item["variation"])
            match = __import__("re").search(r"__variation(\d+)__", str(item["relative_path"]))
            if match is None:
                raise ValueError(f"missing variation in RLBench episode: {item}")
            return int(match.group(1))
        episodes = [
            RLBenchEpisode(
                task=str(item["task"]),
                task_index=task_vocabulary.index(str(item["task"])),
                path=(
                    Path(item["absolute_path"])
                    if "absolute_path" in item
                    else root / item["relative_path"]
                ).resolve(),
                variation=variation_of(item),
                episode_index=int(item["episode_index"]),
                frames=int(item["frames"]),
                min_training_timestep=int(item.get("min_training_timestep", 0)),
            )
            for item in payload["episodes"]
            if item["split"] == split and item["task"] in selected_tasks
        ]
        temporal = payload["temporal_contract"]
        return cls(
            episodes,
            normalizer=RLBenchNormalizer.from_dict(payload["normalization"]["train"]),
            context_frames=int(temporal["context_frames"]),
            horizon=int(temporal["horizon"]),
            frame_interval=int(temporal["frame_interval"]),
            window_stride=int(temporal["window_stride"]),
            image_size=int(temporal["image_size"]),
            state_representation=str(payload.get("state_representation", "joint_gripper")),
            persistent_initial_frame=bool(payload.get("persistent_initial_frame", False)),
            **kwargs,
        )

    def _build_index(self, max_windows: int | None) -> None:
        groups: dict[str, list[RLBenchWindow]] = defaultdict(list)
        future_span = self.horizon * self.frame_interval
        for episode_position, episode in enumerate(self.episodes):
            if not episode.path.is_dir():
                raise FileNotFoundError(episode.path)
            if not 0 <= episode.min_training_timestep < episode.frames:
                raise ValueError(f"invalid training start frame: {episode.path}")
            last_timestep = episode.frames - future_span - 1
            for timestep in range(
                episode.min_training_timestep,
                max(last_timestep + 1, episode.min_training_timestep),
                self.window_stride,
            ):
                groups[episode.task].append(RLBenchWindow(episode_position, timestep))
        ordered: list[RLBenchWindow] = []
        maximum = max((len(values) for values in groups.values()), default=0)
        task_names = sorted(groups)
        for rank in range(maximum):
            for task in task_names:
                if rank < len(groups[task]):
                    ordered.append(groups[task][rank])
        if max_windows is not None:
            if max_windows < 1:
                raise ValueError("max_windows must be positive")
            ordered = ordered[:max_windows]
        if not ordered:
            raise ValueError("no valid RLBench temporal windows found")
        self.windows = ordered

    def __len__(self) -> int:
        return len(self.windows)

    def sampling_weights(self, mode: str = "task-balanced") -> torch.Tensor:
        if mode not in {
            "natural", "task-balanced", "task-phase-balanced",
            "task-phase-source-balanced",
        }:
            raise ValueError(f"unsupported RLBench sampling mode: {mode}")
        if mode == "natural":
            return torch.ones(len(self.windows), dtype=torch.double)
        keys: list[str | tuple[str, int] | tuple[str, str, int]] = []
        for window in self.windows:
            episode = self.episodes[window.episode_index]
            if mode == "task-balanced":
                keys.append(episode.task)
                continue
            if episode.task == "plug_charger_in_power_supply":
                actions, _ = self._arrays(window.episode_index)
                gripper = actions[episode.min_training_timestep:, 6]
                closed = np.flatnonzero(gripper < 0.5)
                effective_frames = episode.frames - episode.min_training_timestep
                relative_timestep = window.timestep - episode.min_training_timestep
                close_at = int(closed[0]) if len(closed) else effective_frames
                reopened = np.flatnonzero(
                    (np.arange(len(gripper)) > close_at) & (gripper >= 0.5)
                )
                reopen_at = int(reopened[0]) if len(reopened) else effective_frames
                if relative_timestep < close_at:
                    phase = int(2 * relative_timestep / max(close_at, 1))
                else:
                    progress = (relative_timestep - close_at) / max(reopen_at - close_at, 1)
                    phase = 2 if progress < 0.5 else 3 if progress < 0.8 else 4
            else:
                phase = min(4, int(
                    5 * (window.timestep - episode.min_training_timestep)
                    / max(episode.frames - episode.min_training_timestep, 1)
                ))
            if mode == "task-phase-source-balanced":
                source = (
                    "onpolicy_contextual" if episode.episode_index >= 3000
                    else "onpolicy_legacy" if episode.episode_index >= 2000
                    else "start_perturb" if episode.episode_index >= 1000
                    else "original"
                )
                keys.append((episode.task, source, phase))
            else:
                keys.append((episode.task, phase))
        counts: dict[str | tuple[str, int] | tuple[str, str, int], int] = defaultdict(int)
        phases_per_task: dict[str, set[int]] = defaultdict(set)
        phases_per_source: dict[tuple[str, str], set[int]] = defaultdict(set)
        sources_per_task: dict[str, set[str]] = defaultdict(set)
        for key in keys:
            counts[key] += 1
            if isinstance(key, tuple) and len(key) == 2:
                phases_per_task[key[0]].add(key[1])
            elif isinstance(key, tuple) and len(key) == 3:
                phases_per_source[(key[0], key[1])].add(key[2])
                sources_per_task[key[0]].add(key[1])
        if mode == "task-balanced":
            weights = torch.tensor([1.0 / counts[key] for key in keys], dtype=torch.double)
        elif mode == "task-phase-balanced":
            weights = torch.tensor(
                [1.0 / (counts[key] * len(phases_per_task[key[0]])) for key in keys],
                dtype=torch.double,
            )
        else:
            weights = torch.tensor(
                [
                    1.0 / (
                        counts[key]
                        * len(sources_per_task[key[0]])
                        * len(phases_per_source[(key[0], key[1])])
                    )
                    for key in keys
                ],
                dtype=torch.double,
            )
        return weights * (len(weights) / weights.sum())

    def _arrays(self, episode_position: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._array_cache.get(episode_position)
        if cached is not None:
            return cached
        episode = self.episodes[episode_position]
        actions = np.load(episode.path / "actions.npy")
        joints = np.load(episode.path / "qpos.npy")
        if self.state_representation == "joint_gripper":
            states = joints
        else:
            ee_pose = np.load(episode.path / "ee_pose.npy")
            if ee_pose.shape != (episode.frames, 7):
                raise ValueError(f"RLBench EE-pose mismatch in {episode.path}: {ee_pose.shape}")
            states = np.concatenate((ee_pose, joints[:, 7:8]), axis=1)
        if actions.shape != (episode.frames, 7) or states.shape != (episode.frames, 8):
            raise ValueError(
                f"RLBench array mismatch in {episode.path}: actions={actions.shape}, states={states.shape}"
            )
        cached = (actions.astype(np.float32), states.astype(np.float32))
        self._array_cache[episode_position] = cached
        return cached

    def _frames(self, episode: RLBenchEpisode, folder: str, indices: np.ndarray) -> torch.Tensor:
        frames = []
        for index in indices:
            path = episode.path / folder / f"{int(index):06d}.png"
            if not path.exists():
                raise FileNotFoundError(path)
            frames.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
        tensor = torch.from_numpy(np.stack(frames).copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (self.image_size, self.image_size):
            tensor = F.interpolate(
                tensor, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
        return tensor

    @staticmethod
    def _close_mmap(value: np.ndarray) -> None:
        mapping = getattr(value, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()

    def _cached_mmap(
        self, cache: OrderedDict[int, np.ndarray], episode_position: int
    ) -> np.ndarray | None:
        try:
            value = cache.pop(episode_position)
        except KeyError:
            return None
        cache[episode_position] = value
        return value

    def _remember_mmap(
        self,
        cache: OrderedDict[int, np.ndarray],
        episode_position: int,
        value: np.ndarray,
    ) -> np.ndarray:
        previous = cache.pop(episode_position, None)
        if previous is not None and previous is not value:
            self._close_mmap(previous)
        cache[episode_position] = value
        while len(cache) > self.max_cached_episodes:
            _, evicted = cache.popitem(last=False)
            self._close_mmap(evicted)
        return value

    def close(self) -> None:
        for cache in (self._feature_cache, self._spatial_cache):
            for value in cache.values():
                self._close_mmap(value)
            cache.clear()

    def __del__(self) -> None:
        # Interpreter shutdown can partially tear down attributes.
        try:
            self.close()
        except (AttributeError, TypeError):
            pass

    def _features(self, episode_position: int) -> np.ndarray:
        cached = self._cached_mmap(self._feature_cache, episode_position)
        if cached is not None:
            return cached
        if self.feature_cache_root is None:
            raise RuntimeError("RLBench feature cache is not configured")
        episode = self.episodes[episode_position]
        path = (
            self.feature_cache_root / episode.task / f"variation_{episode.variation}"
            / f"episode_{episode.episode_index:03d}.npy"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        cached = np.load(path, mmap_mode="r")
        if cached.ndim != 3 or cached.shape[0] != episode.frames or cached.shape[1] != 2:
            raise ValueError(f"invalid RLBench feature cache shape {cached.shape}: {path}")
        if cached.shape[-1] < 1:
            raise ValueError(f"empty RLBench feature width: {path}")
        return self._remember_mmap(self._feature_cache, episode_position, cached)

    def _spatial_features(self, episode_position: int, *, highres: bool = False) -> np.ndarray:
        cache = self._highres_spatial_cache if highres else self._spatial_cache
        root = self.highres_spatial_cache_root if highres else self.spatial_cache_root
        grid_size = self.highres_query_grid_size if highres else self.spatial_grid_size
        cached = self._cached_mmap(cache, episode_position)
        if cached is not None:
            return cached
        if root is None:
            raise RuntimeError("RLBench spatial cache is not configured")
        episode = self.episodes[episode_position]
        path = (
            root / episode.task / f"variation_{episode.variation}"
            / f"episode_{episode.episode_index:03d}.npy"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        cached = np.load(path, mmap_mode="r")
        expected = (
            episode.frames, 2, 3, grid_size, grid_size
        )
        if cached.shape != expected or cached.dtype != np.uint8:
            raise ValueError(f"invalid RLBench spatial cache {cached.shape}/{cached.dtype}: {path}")
        return self._remember_mmap(cache, episode_position, cached)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        window = self.windows[index]
        episode = self.episodes[window.episode_index]
        actions, states = self._arrays(window.episode_index)
        context_indices = window.timestep - np.arange(
            self.context_frames - 1, -1, -1, dtype=np.int64
        ) * self.frame_interval
        context_indices = np.maximum(context_indices, 0)
        if self.persistent_initial_frame:
            context_indices[0] = 0
        action_indices = window.timestep + np.arange(self.horizon, dtype=np.int64) * self.frame_interval
        future_indices = window.timestep + np.arange(1, self.horizon + 1, dtype=np.int64) * self.frame_interval
        phase = np.minimum(
            (
                (action_indices.astype(np.float32) - episode.min_training_timestep)
                / max(episode.frames - episode.min_training_timestep - 1, 1)
                * 5
            ).astype(np.int64), 4
        )
        value = {
            "robot_state": torch.from_numpy(
                self.normalizer.normalize_states(states[context_indices].copy())
            ),
            "task_index": torch.tensor(episode.task_index, dtype=torch.long),
            "future_actions": torch.from_numpy(
                self.normalizer.normalize_actions(actions[action_indices].copy())
            ),
            "phase_labels": torch.from_numpy(phase),
            "task": episode.task,
            "episode_index": episode.episode_index,
            "timestep": window.timestep,
        }
        if self.feature_cache_root is None:
            value.update({
                "context_rgb": self._frames(episode, "head_images", context_indices),
                "context_wrist": self._frames(episode, "left_wrist_images", context_indices),
                "future_rgb": self._frames(episode, "head_images", future_indices),
            })
        else:
            features = self._features(window.episode_index)
            value.update({
                "context_visual": torch.from_numpy(
                    np.asarray(features[context_indices], dtype=np.float32).copy()
                ),
                "future_visual": torch.from_numpy(
                    np.asarray(features[future_indices, 0], dtype=np.float32).copy()
                ),
            })
        if self.spatial_cache_root is not None:
            spatial = self._spatial_features(window.episode_index)
            value["context_spatial"] = torch.from_numpy(
                np.asarray(spatial[context_indices], dtype=np.float32).copy()
            ).div(127.5).sub(1.0)
        if self.highres_spatial_cache_root is not None:
            highres = self._spatial_features(window.episode_index, highres=True)
            value["context_highres_spatial"] = torch.from_numpy(
                np.asarray(highres[context_indices], dtype=np.float32).copy()
            ).div(127.5).sub(1.0)
        return value
