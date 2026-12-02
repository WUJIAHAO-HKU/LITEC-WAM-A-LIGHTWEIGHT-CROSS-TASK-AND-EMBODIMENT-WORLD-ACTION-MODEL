"""Streaming Table30-v2 ARX5 adapter for Embodiment-Isolated WAM training.

The official release contains observations and measured robot states rather
than a separate commanded-action file.  We therefore use the future measured
joint target and gripper width as the imitation target.  Windows are split at
the episode level by the manifest builder; no frame from an episode can occur
in more than one split.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


ARX5_TASKS = (
    # Preserve the four-task manifest indices so existing routed adapters load
    # unchanged; newly released/ranked tasks are appended to the vocabulary.
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
    "arrange_flowers",
    "pick_out_the_green_blocks",
    "water_the_flowers",
)

# Official RoboChallenge ARX5 naming contract.  The released raw camera names
# are normalized locally as cam_arm/cam_global/cam_side; the online API calls
# those physical views left_hand/right_hand/high respectively.
ARX5_OFFICIAL_CAMERA_MAP = {
    "cam_arm": "left_hand",
    "cam_global": "right_hand",
    "cam_side": "high",
}


@dataclass(frozen=True)
class ARX5Normalizer:
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if len(self.action_mean) != 7 or len(self.action_std) != 7:
            raise ValueError("ARX5 action statistics must be 7D")
        if len(self.state_mean) != 14 or len(self.state_std) != 14:
            raise ValueError("ARX5 state statistics must be 14D")
        values = (*self.action_mean, *self.action_std, *self.state_mean, *self.state_std)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("ARX5 statistics must be finite")
        if any(value <= self.epsilon for value in (*self.action_std, *self.state_std)):
            raise ValueError("ARX5 standard deviations must be positive")

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "ARX5Normalizer":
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
class ARX5Episode:
    task: str
    task_index: int
    path: Path
    episode_name: str
    frames: int
    robot_id: str


@dataclass(frozen=True)
class ARX5Window:
    episode_index: int
    timestep: int


def state_vector(row: Mapping[str, object]) -> np.ndarray:
    joints = np.asarray(row["joint_positions"], dtype=np.float32)
    velocities = np.asarray(row["joint_velocities"], dtype=np.float32)
    if joints.shape != (6,) or velocities.shape != (6,):
        raise ValueError("ARX5 joint position/velocity must be 6D")
    return np.concatenate(
        (
            joints,
            velocities,
            np.asarray(
                [row["gripper_width"], row.get("gripper_velocity", 0.0)],
                dtype=np.float32,
            ),
        )
    )


def action_vector(row: Mapping[str, object]) -> np.ndarray:
    joints = np.asarray(row["joint_positions"], dtype=np.float32)
    if joints.shape != (6,):
        raise ValueError("ARX5 joint position must be 6D")
    return np.concatenate(
        (joints, np.asarray([row["gripper_width"]], dtype=np.float32))
    )


class RoboChallengeARX5Dataset(Dataset):
    """Temporal ARX5 windows streamed directly from the official MP4 files."""

    def __init__(
        self,
        episodes: list[ARX5Episode],
        *,
        normalizer: ARX5Normalizer,
        context_frames: int = 5,
        horizon: int = 8,
        frame_interval: int = 2,
        window_stride: int = 4,
        image_size: int = 64,
        feature_cache_root: str | Path | None = None,
        feature_cache_mmap: bool = False,
        state_mode: str = "recorded",
        velocity_scale: tuple[float, ...] | None = None,
        velocity_bias: tuple[float, ...] | None = None,
        max_windows: int | None = None,
    ) -> None:
        if not episodes:
            raise ValueError("at least one ARX5 episode is required")
        if min(context_frames, horizon, frame_interval, window_stride) < 1:
            raise ValueError("temporal configuration must be positive")
        if image_size < 16:
            raise ValueError("image size must be at least 16")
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
        self.feature_cache_mmap = bool(feature_cache_mmap)
        if state_mode not in {"recorded", "online-derived", "calibrated-derived"}:
            raise ValueError(f"unsupported ARX5 state mode: {state_mode}")
        self.state_mode = state_mode
        self.velocity_scale = np.asarray(
            np.ones(7) if velocity_scale is None else velocity_scale, dtype=np.float32
        )
        self.velocity_bias = np.asarray(
            np.zeros(7) if velocity_bias is None else velocity_bias, dtype=np.float32
        )
        if self.velocity_scale.shape != (7,) or self.velocity_bias.shape != (7,):
            raise ValueError("ARX5 velocity calibration must be 7D")
        self.windows: list[ARX5Window] = []
        self._state_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._video_handles: dict[tuple[int, str], cv2.VideoCapture] = {}
        self._feature_handles: dict[int, np.ndarray] = {}
        self._build_index(max_windows)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str,
        dataset_root: str | Path | None = None,
        tasks: tuple[str, ...] | list[str] | None = None,
        feature_cache_root: str | Path | None = None,
        available_cache_only: bool = False,
        state_mode: str = "recorded",
        **kwargs,
    ) -> "RoboChallengeARX5Dataset":
        manifest_path = Path(manifest_path).resolve()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "sparseroute-wam.robochallenge-arx5-manifest.v1":
            raise ValueError("unsupported RoboChallenge ARX5 manifest schema")
        root = Path(dataset_root or payload["dataset_root"]).resolve()
        manifest_tasks = tuple(payload["tasks"])
        selected_tasks = frozenset(manifest_tasks if tasks is None else tasks)
        unknown = selected_tasks - set(manifest_tasks)
        if unknown:
            raise ValueError(f"tasks are absent from manifest: {sorted(unknown)}")
        selected: list[ARX5Episode] = []
        cache_root = (
            None if feature_cache_root is None else Path(feature_cache_root).resolve()
        )
        frame_interval = int(payload["temporal_contract"]["frame_interval"])
        for item in payload["episodes"]:
            if item["split"] != split or item["task"] not in selected_tasks:
                continue
            task = str(item["task"])
            if available_cache_only:
                if cache_root is None:
                    raise ValueError("available-cache-only requires a feature cache root")
                cache_path = cache_root / task / f"{item['episode_name']}.npy"
                if not cache_path.is_file():
                    continue
                cached = np.load(cache_path, mmap_mode="r")
                cached_frames = (
                    int(item["frames"]) + frame_interval - 1
                ) // frame_interval
                if cached.ndim != 3 or cached.shape[:2] != (cached_frames, 3):
                    continue
            selected.append(
                ARX5Episode(
                    task=task,
                    task_index=manifest_tasks.index(task),
                    path=(root / item["relative_path"]).resolve(),
                    episode_name=str(item["episode_name"]),
                    frames=int(item["frames"]),
                    robot_id=str(item["robot_id"]),
                )
            )
        configuration = payload["temporal_contract"]
        calibration = payload.get("online_state_calibration", {})
        if state_mode == "calibrated-derived" and not calibration:
            raise ValueError("manifest lacks online state calibration")
        return cls(
            selected,
            normalizer=ARX5Normalizer.from_dict(payload["normalization"]["train"]),
            context_frames=int(configuration["context_frames"]),
            horizon=int(configuration["horizon"]),
            frame_interval=int(configuration["frame_interval"]),
            window_stride=int(configuration["window_stride"]),
            feature_cache_root=cache_root,
            state_mode=state_mode,
            velocity_scale=tuple(calibration.get("scale", np.ones(7))),
            velocity_bias=tuple(calibration.get("bias", np.zeros(7))),
            **kwargs,
        )

    def _build_index(self, max_windows: int | None) -> None:
        future_span = self.horizon * self.frame_interval
        candidates: dict[str, list[list[ARX5Window]]] = defaultdict(list)
        all_episode_windows: list[list[ARX5Window]] = []
        for episode_index, episode in enumerate(self.episodes):
            if not episode.path.is_dir():
                raise FileNotFoundError(episode.path)
            last_timestep = episode.frames - future_span - 1
            episode_windows = [
                ARX5Window(episode_index, timestep)
                for timestep in range(
                    0, max(last_timestep + 1, 0), self.window_stride
                )
            ]
            all_episode_windows.append(episode_windows)
            if episode_windows:
                candidates[episode.task].append(episode_windows)
        total_windows = sum(
            len(windows)
            for task_episodes in candidates.values()
            for windows in task_episodes
        )
        if max_windows is None or max_windows >= total_windows:
            for windows in all_episode_windows:
                self.windows.extend(windows)
            if not self.windows:
                raise ValueError("no valid ARX5 temporal windows found")
            return

        if max_windows < 1:
            raise ValueError("max_windows must be positive")
        task_names = sorted(candidates)
        task_capacities = [
            sum(len(windows) for windows in candidates[task]) for task in task_names
        ]
        task_allocations = self._balanced_allocations(task_capacities, max_windows)
        selected_by_task: dict[str, list[ARX5Window]] = {}
        for task, task_budget in zip(task_names, task_allocations):
            task_episodes = candidates[task]
            episode_allocations = self._balanced_allocations(
                [len(windows) for windows in task_episodes], task_budget
            )
            selected_by_episode: list[list[ARX5Window]] = []
            for windows, episode_budget in zip(task_episodes, episode_allocations):
                if episode_budget == 0:
                    selected_by_episode.append([])
                    continue
                if episode_budget == 1:
                    indices = [len(windows) // 2]
                else:
                    indices = np.rint(
                        np.linspace(0, len(windows) - 1, episode_budget)
                    ).astype(np.int64).tolist()
                selected_by_episode.append([windows[index] for index in indices])
            selected_by_task[task] = self._round_robin(selected_by_episode)
        self.windows = self._round_robin(
            [selected_by_task[task] for task in task_names]
        )
        if len(self.windows) != max_windows:
            raise RuntimeError(
                f"stratified window selection produced {len(self.windows)}, "
                f"expected {max_windows}"
            )
        if not self.windows:
            raise ValueError("no valid ARX5 temporal windows found")

    @staticmethod
    def _balanced_allocations(capacities: list[int], budget: int) -> list[int]:
        if budget < 0 or budget > sum(capacities):
            raise ValueError("allocation budget exceeds capacity")
        allocations = [0] * len(capacities)
        remaining = budget
        while remaining:
            active = [
                index
                for index, capacity in enumerate(capacities)
                if allocations[index] < capacity
            ]
            if not active:
                raise RuntimeError("allocation has no remaining capacity")
            share = max(1, remaining // len(active))
            for index in active:
                amount = min(share, capacities[index] - allocations[index], remaining)
                allocations[index] += amount
                remaining -= amount
                if remaining == 0:
                    break
        return allocations

    @staticmethod
    def _round_robin(groups: list[list[ARX5Window]]) -> list[ARX5Window]:
        selected: list[ARX5Window] = []
        maximum = max((len(group) for group in groups), default=0)
        for rank in range(maximum):
            for group in groups:
                if rank < len(group):
                    selected.append(group[rank])
        return selected

    def __len__(self) -> int:
        return len(self.windows)

    def sampling_weights(self, mode: str) -> torch.Tensor:
        """Return deterministic inverse-frequency weights for macro training."""
        if mode not in {"natural", "task-balanced", "task-robot-balanced"}:
            raise ValueError(f"unsupported sampling mode: {mode}")
        if mode == "natural":
            return torch.ones(len(self.windows), dtype=torch.double)
        keys = []
        counts: dict[tuple[str, ...], int] = defaultdict(int)
        for window in self.windows:
            episode = self.episodes[window.episode_index]
            key = (
                (episode.task,)
                if mode == "task-balanced"
                else (episode.task, episode.robot_id)
            )
            keys.append(key)
            counts[key] += 1
        weights = torch.tensor(
            [1.0 / counts[key] for key in keys], dtype=torch.double
        )
        return weights * (len(weights) / weights.sum())

    def __getstate__(self) -> dict:
        value = self.__dict__.copy()
        value["_video_handles"] = {}
        return value

    def close(self) -> None:
        for handle in self._video_handles.values():
            handle.release()
        self._video_handles.clear()

    def _states(
        self, episode_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._state_cache.get(episode_index)
        if cached is not None:
            return cached
        path = self.episodes[episode_index].path / "states" / "states.jsonl"
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        timestamps: list[float] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                states.append(state_vector(row))
                actions.append(action_vector(row))
                timestamps.append(float(row["timestamp"]))
        state_array = np.stack(states).astype(np.float32, copy=False)
        action_array = np.stack(actions).astype(np.float32, copy=False)
        timestamp_array = np.asarray(timestamps, dtype=np.float64)
        expected = self.episodes[episode_index].frames
        if (
            state_array.shape != (expected, 14)
            or action_array.shape != (expected, 7)
            or timestamp_array.shape != (expected,)
        ):
            raise ValueError(
                f"state/frame mismatch for {path}: {state_array.shape}, expected {expected}"
            )
        cached = (state_array, action_array, timestamp_array)
        self._state_cache[episode_index] = cached
        return cached

    def _features(self, episode_index: int) -> np.ndarray:
        if self.feature_cache_root is None:
            raise RuntimeError("feature cache is not configured")
        cached = self._feature_handles.get(episode_index)
        if cached is not None:
            return cached
        episode = self.episodes[episode_index]
        path = self.feature_cache_root / episode.task / f"{episode.episode_name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen visual feature cache: {path}")
        # Full-corpus training can touch thousands of episodes and therefore
        # defaults to in-memory arrays. Evaluation touches only the validation
        # split, where mmap avoids reloading several GB for every candidate.
        cached = np.load(path, mmap_mode="r" if self.feature_cache_mmap else None)
        cached_frames = (episode.frames + self.frame_interval - 1) // self.frame_interval
        if cached.ndim != 3 or cached.shape[:2] != (cached_frames, 3):
            raise ValueError(f"invalid visual feature cache shape {cached.shape}: {path}")
        self._feature_handles[episode_index] = cached
        return cached

    def _video(self, episode_index: int, camera: str) -> cv2.VideoCapture:
        key = (episode_index, camera)
        handle = self._video_handles.get(key)
        if handle is None:
            path = self.episodes[episode_index].path / "videos" / f"{camera}_rgb.mp4"
            handle = cv2.VideoCapture(str(path))
            if not handle.isOpened():
                raise FileNotFoundError(f"unable to open video: {path}")
            self._video_handles[key] = handle
        return handle

    def _frames(
        self, episode_index: int, camera: str, indices: np.ndarray
    ) -> torch.Tensor:
        handle = self._video(episode_index, camera)
        requested = [int(value) for value in indices]
        first, last = min(requested), max(requested)
        handle.set(cv2.CAP_PROP_POS_FRAMES, first)
        selected: dict[int, np.ndarray] = {}
        wanted = set(requested)
        for frame_index in range(first, last + 1):
            ok, frame = handle.read()
            if not ok:
                raise RuntimeError(f"video ended before frame {frame_index}")
            if frame_index in wanted:
                selected[frame_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        array = np.stack([selected[index] for index in requested])
        tensor = torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (self.image_size, self.image_size):
            tensor = F.interpolate(
                tensor,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return tensor

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        window = self.windows[index]
        episode = self.episodes[window.episode_index]
        states, actions, timestamps = self._states(window.episode_index)
        context_indices = window.timestep - np.arange(
            self.context_frames - 1, -1, -1, dtype=np.int64
        ) * self.frame_interval
        context_indices = np.maximum(context_indices, 0)
        future_indices = window.timestep + np.arange(
            1, self.horizon + 1, dtype=np.int64
        ) * self.frame_interval
        history_indices = window.timestep - np.arange(
            self.context_frames, 0, -1, dtype=np.int64
        ) * self.frame_interval
        history_valid = history_indices >= 0
        history_indices = np.maximum(history_indices, 0)

        raw_actions = actions[future_indices].copy()
        normalized_actions = self.normalizer.normalize_actions(raw_actions)
        action_history = self.normalizer.normalize_actions(actions[history_indices].copy())
        action_history[~history_valid] = 0.0
        context_states = states[context_indices].copy()
        if self.state_mode != "recorded":
            previous_indices = np.maximum(context_indices - self.frame_interval, 0)
            delta_time = np.maximum(
                timestamps[context_indices] - timestamps[previous_indices], 1e-3
            ).astype(np.float32)
            derived_velocity = (
                actions[context_indices] - actions[previous_indices]
            ) / delta_time[:, None]
            if self.state_mode == "calibrated-derived":
                derived_velocity = (
                    derived_velocity * self.velocity_scale + self.velocity_bias
                )
            context_states[:, 6:12] = derived_velocity[:, :6]
            context_states[:, 13] = derived_velocity[:, 6]
        normalized_states = self.normalizer.normalize_states(context_states)
        phase_labels = np.minimum(
            (future_indices.astype(np.float32) / max(episode.frames - 1, 1) * 5).astype(
                np.int64
            ),
            4,
        )

        result = {
            "robot_state": torch.from_numpy(normalized_states),
            "future_actions": torch.from_numpy(normalized_actions),
            "future_actions_raw": torch.from_numpy(raw_actions),
            "action_history": torch.from_numpy(action_history),
            "phase_labels": torch.from_numpy(phase_labels),
            "task_index": torch.tensor(episode.task_index, dtype=torch.long),
            "task_instruction": episode.task,
            "episode_name": episode.episode_name,
            "robot_id": episode.robot_id,
            "timestep": window.timestep,
        }
        if self.feature_cache_root is not None:
            features = self._features(window.episode_index)
            if np.any(context_indices % self.frame_interval) or np.any(
                future_indices % self.frame_interval
            ):
                raise RuntimeError("window indices are not aligned to cached frame interval")
            cached_context_indices = context_indices // self.frame_interval
            cached_future_indices = future_indices // self.frame_interval
            result["context_visual"] = torch.from_numpy(
                np.asarray(features[cached_context_indices], dtype=np.float32).copy()
            )
            result["future_visual"] = torch.from_numpy(
                np.asarray(features[cached_future_indices, 0], dtype=np.float32).copy()
            )
        else:
            result.update(
                {
                    "context_rgb": self._frames(
                        window.episode_index, "cam_global", context_indices
                    ),
                    "context_wrist": self._frames(
                        window.episode_index, "cam_arm", context_indices
                    ),
                    "context_side": self._frames(
                        window.episode_index, "cam_side", context_indices
                    ),
                    "future_rgb": self._frames(
                        window.episode_index, "cam_global", future_indices
                    ),
                }
            )
        return result
