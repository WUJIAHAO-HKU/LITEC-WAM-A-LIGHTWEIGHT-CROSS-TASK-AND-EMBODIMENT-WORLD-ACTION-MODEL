"""Streaming LIBERO HDF5 adapter for joint action/world modeling.

The adapter never materializes RGB frames on disk.  Each worker lazily opens
the source HDF5 files and reads only the requested temporal window.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LiberoWindow:
    file_index: int
    demo_name: str
    timestep: int
    num_samples: int


@dataclass(frozen=True)
class ActionNormalizer:
    """Reversible LIBERO action transform fitted on train demos only.

    Cartesian/rotation dimensions 0:6 are standardized.  The binary gripper
    command stays in its original {-1,+1} representation.
    """

    mean: tuple[float, ...]
    std: tuple[float, ...]
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if len(self.mean) != 6 or len(self.std) != 6:
            raise ValueError("action normalizer expects six continuous dimensions")
        if any(not np.isfinite(value) for value in (*self.mean, *self.std)):
            raise ValueError("action statistics must be finite")
        if any(value <= self.epsilon for value in self.std):
            raise ValueError("action standard deviations must be positive")

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ActionNormalizer":
        return cls(
            mean=tuple(float(value) for value in payload["continuous_mean"]),
            std=tuple(float(value) for value in payload["continuous_std"]),
        )

    def normalize(self, actions: np.ndarray) -> np.ndarray:
        output = np.asarray(actions, dtype=np.float32).copy()
        output[..., :6] = (
            output[..., :6] - np.asarray(self.mean, dtype=np.float32)
        ) / np.asarray(self.std, dtype=np.float32)
        return output


@dataclass(frozen=True)
class PhaseLabeler:
    """Train-split-frozen action phase labels for router supervision."""

    translation_active: float
    translation_high: float
    rotation_high: float
    closed_is_positive: bool = False

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PhaseLabeler":
        thresholds = payload["thresholds"]
        if not isinstance(thresholds, Mapping):
            raise ValueError("phase thresholds must be a mapping")
        names = payload.get("names")
        if names != [
            "idle_or_precision",
            "free_translation",
            "rotation_dominant",
            "gripper_close",
            "closed_transport",
            "gripper_open",
            "terminal_settle",
            "mixed_motion",
        ]:
            raise ValueError("unsupported phase label order")
        convention = str(
            payload.get(
                "gripper_convention",
                "legacy_minus_one_closed_plus_one_open",
            )
        )
        if convention not in {
            "legacy_minus_one_closed_plus_one_open",
            "minus_one_open_plus_one_closed",
        }:
            raise ValueError(f"unsupported gripper convention: {convention}")
        return cls(
            translation_active=float(thresholds["translation_active_q25"]),
            translation_high=float(thresholds["translation_high_q75"]),
            rotation_high=float(thresholds["rotation_high_q75"]),
            closed_is_positive=convention == "minus_one_open_plus_one_closed",
        )

    def label(
        self,
        actions: np.ndarray,
        previous_gripper: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        previous_gripper = np.asarray(previous_gripper, dtype=np.float32)
        rewards = np.asarray(rewards)
        dones = np.asarray(dones)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError("phase labeler expects [H,7] actions")
        if previous_gripper.shape != (actions.shape[0],):
            raise ValueError("previous gripper shape mismatch")
        labels = np.zeros(actions.shape[0], dtype=np.int64)
        translation = np.linalg.norm(actions[:, :3], axis=-1)
        rotation = np.linalg.norm(actions[:, 3:6], axis=-1)
        current_gripper = actions[:, 6]
        terminal = (rewards > 0) | (dones > 0)
        if self.closed_is_positive:
            closing = (previous_gripper < 0) & (current_gripper >= 0)
            opening = (previous_gripper >= 0) & (current_gripper < 0)
            closed = current_gripper >= 0
        else:
            # Reproduce v1 manifests/checkpoints exactly.  Their convention
            # was inverted, so new corrected runs must use a v2 manifest.
            closing = (previous_gripper >= 0) & (current_gripper < 0)
            opening = (previous_gripper < 0) & (current_gripper >= 0)
            closed = current_gripper < 0
        closed_transport = closed & (
            translation >= self.translation_active
        )
        mixed = (translation >= self.translation_high) & (
            rotation >= self.rotation_high
        )
        rotation_dominant = rotation >= self.rotation_high
        translating = translation >= self.translation_active
        labels[translating] = 1
        labels[rotation_dominant] = 2
        labels[mixed] = 7
        labels[closed_transport] = 4
        labels[opening] = 5
        labels[closing] = 3
        labels[terminal] = 6
        return labels


@dataclass(frozen=True)
class InstructionTokenizer:
    """Compact manifest-frozen word tokenizer for benchmark instructions."""

    vocabulary: Mapping[str, int]
    max_tokens: int = 16

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "InstructionTokenizer":
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, Mapping):
            raise ValueError("language vocabulary must be a mapping")
        normalized = {str(token): int(index) for token, index in vocabulary.items()}
        if normalized.get("<pad>") != 0 or normalized.get("<unk>") != 1:
            raise ValueError("language vocabulary reserves pad=0 and unk=1")
        indices = sorted(normalized.values())
        if indices != list(range(len(indices))):
            raise ValueError("language vocabulary indices must be contiguous")
        return cls(normalized, int(payload.get("max_tokens", 16)))

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        words = re.findall(r"[a-z0-9]+", text.lower())[: self.max_tokens]
        ids = np.zeros(self.max_tokens, dtype=np.int64)
        mask = np.zeros(self.max_tokens, dtype=np.bool_)
        for position, word in enumerate(words):
            ids[position] = self.vocabulary.get(word, 1)
            mask[position] = True
        if not words:
            ids[0] = 1
            mask[0] = True
        return ids, mask

    def denormalize(self, actions: np.ndarray) -> np.ndarray:
        output = np.asarray(actions, dtype=np.float32).copy()
        output[..., :6] = (
            output[..., :6] * np.asarray(self.std, dtype=np.float32)
            + np.asarray(self.mean, dtype=np.float32)
        )
        return output


def task_name_from_path(path: Path) -> str:
    name = path.stem
    name = re.sub(r"_demo$", "", name)
    name = re.sub(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", name)
    return name.replace("_", " ").strip()


def language_features(text: str, dim: int = 64) -> np.ndarray:
    """Stable dependency-free language feature used by the first baseline.

    This is intentionally a baseline, not the final language encoder.  It lets
    data/model integration be tested without silently downloading a text model.
    """

    digest = hashlib.shake_256(text.encode("utf-8")).digest(dim)
    values = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
    return values / 127.5 - 1.0


class LiberoHDF5Dataset(Dataset):
    """Temporal windows from official LIBERO demonstration HDF5 files."""

    def __init__(
        self,
        files: Iterable[str | Path],
        *,
        context_frames: int = 5,
        horizon: int = 8,
        image_size: int = 64,
        include_wrist: bool = True,
        stride: int = 1,
        initial_window_repeats: int = 0,
        max_windows: int | None = None,
        allowed_demos: Mapping[str, Iterable[str]] | None = None,
        action_normalizer: ActionNormalizer | None = None,
        phase_labeler: PhaseLabeler | None = None,
        instruction_tokenizer: InstructionTokenizer | None = None,
        phase_language_plans: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self.files = tuple(Path(p).resolve() for p in files)
        if not self.files:
            raise ValueError("at least one LIBERO HDF5 file is required")
        if (
            context_frames < 2
            or horizon < 1
            or image_size < 16
            or stride < 1
            or initial_window_repeats < 0
        ):
            raise ValueError("invalid temporal/image configuration")
        self.context_frames = int(context_frames)
        self.horizon = int(horizon)
        self.image_size = int(image_size)
        self.include_wrist = bool(include_wrist)
        self.stride = int(stride)
        self.initial_window_repeats = int(initial_window_repeats)
        self.tasks = tuple(task_name_from_path(path) for path in self.files)
        self.allowed_demos = (
            None
            if allowed_demos is None
            else {
                str(Path(path).resolve()): frozenset(str(name) for name in names)
                for path, names in allowed_demos.items()
            }
        )
        self.action_normalizer = action_normalizer
        self.phase_labeler = phase_labeler
        self.instruction_tokenizer = instruction_tokenizer
        self.phase_language_plans = {
            str(task): tuple(str(prompt).strip() for prompt in prompts)
            for task, prompts in (phase_language_plans or {}).items()
        }
        if any(not prompts or any(not prompt for prompt in prompts)
               for prompts in self.phase_language_plans.values()):
            raise ValueError("phase language plans must contain non-empty prompts")
        self._phase_boundary_cache: dict[tuple[int, str], tuple[int, ...]] = {}
        self.windows: list[LiberoWindow] = []
        self._handles: dict[int, h5py.File] = {}
        self._build_index(max_windows=max_windows)

    def _build_index(self, max_windows: int | None) -> None:
        for file_index, path in enumerate(self.files):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"invalid LIBERO source: {path}")
            with h5py.File(path, "r") as handle:
                if "data" not in handle:
                    raise ValueError(f"missing data group: {path}")
                for demo_name in sorted(handle["data"].keys()):
                    if self.allowed_demos is not None and demo_name not in self.allowed_demos.get(
                        str(path), frozenset()
                    ):
                        continue
                    demo = handle["data"][demo_name]
                    n = int(demo["actions"].shape[0])
                    if demo["actions"].shape[1:] != (7,):
                        raise ValueError(f"expected 7D actions in {path}:{demo_name}")
                    if bool(demo.attrs.get("recovery_supervision", False)):
                        valid_steps = int(demo.attrs.get("valid_steps", n - self.horizon))
                        if not 0 < valid_steps <= n - self.horizon:
                            raise ValueError(f"invalid recovery valid_steps: {path}:{demo_name}")
                        mask = (
                            np.asarray(demo["training_mask"][:valid_steps], dtype=bool)
                            if "training_mask" in demo
                            else np.ones(valid_steps, dtype=bool)
                        )
                        for timestep in np.flatnonzero(mask):
                            self.windows.append(
                                LiberoWindow(file_index, demo_name, int(timestep), n)
                            )
                            if max_windows is not None and len(self.windows) >= max_windows:
                                return
                        continue
                    # Closed-loop inference starts with one observation repeated
                    # context_frames times.  Include the matching padded states
                    # explicitly; the old index began at t=context_frames-1 and
                    # therefore never trained the first four policy decisions.
                    padded_stop = min(self.context_frames - 1, n - self.horizon)
                    for timestep in range(0, padded_stop):
                        for _ in range(self.initial_window_repeats):
                            self.windows.append(
                                LiberoWindow(file_index, demo_name, timestep, n)
                            )
                            if max_windows is not None and len(self.windows) >= max_windows:
                                return
                    first = self.context_frames - 1
                    last_exclusive = n - self.horizon
                    for timestep in range(first, last_exclusive, self.stride):
                        self.windows.append(
                            LiberoWindow(file_index, demo_name, timestep, n)
                        )
                        if max_windows is not None and len(self.windows) >= max_windows:
                            return
        if not self.windows:
            raise ValueError("no valid temporal windows found")

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        split: str,
        dataset_root: str | Path | None = None,
        **kwargs,
    ) -> "LiberoHDF5Dataset":
        manifest_path = Path(manifest_path).resolve()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        schema = payload.get("schema")
        if schema not in {
            "sparseroute-wam.libero-manifest.v1",
            "sparseroute-wam.libero-manifest.v2",
            "sparseroute-wam.libero-manifest.v3",
        }:
            raise ValueError("unsupported LIBERO manifest schema")
        root = Path(dataset_root or payload["dataset_root"]).resolve()
        selected = [entry for entry in payload["demos"] if entry["split"] == split]
        if not selected:
            raise ValueError(f"manifest split is empty: {split}")
        allowed: dict[str, list[str]] = {}
        for entry in selected:
            path = str((root / entry["relative_path"]).resolve())
            allowed.setdefault(path, []).append(entry["demo_name"])
        normalizer = ActionNormalizer.from_dict(payload["action_stats"]["train"])
        phase_labeler = (
            PhaseLabeler.from_dict(payload["phase_contract"])
            if schema in {
                "sparseroute-wam.libero-manifest.v2",
                "sparseroute-wam.libero-manifest.v3",
            }
            else None
        )
        instruction_tokenizer = (
            InstructionTokenizer.from_dict(payload["language_contract"])
            if schema == "sparseroute-wam.libero-manifest.v3"
            else None
        )
        phase_language_plans = payload.get("phase_language_plans", {})
        if not isinstance(phase_language_plans, Mapping):
            raise ValueError("phase_language_plans must be a mapping")
        return cls(
            sorted(allowed),
            allowed_demos=allowed,
            action_normalizer=normalizer,
            phase_labeler=phase_labeler,
            instruction_tokenizer=instruction_tokenizer,
            phase_language_plans=phase_language_plans,
            **kwargs,
        )

    def _phase_language(
        self, file_index: int, demo_name: str, demo: h5py.Group, timestep: int
    ) -> str:
        task = self.tasks[file_index]
        prompts = self.phase_language_plans.get(task)
        if not prompts or len(prompts) == 1:
            return prompts[0] if prompts else task
        key = (file_index, demo_name)
        boundaries = self._phase_boundary_cache.get(key)
        if boundaries is None:
            gripper = np.asarray(demo["actions"][:, 6], dtype=np.float32)
            transitions = tuple(
                (int(index), 1 if gripper[index] > 0 else -1)
                for index in np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
            )
            needed = len(prompts) - 1
            expected_signs = tuple(1 if index % 2 == 0 else -1 for index in range(needed))
            selected: list[int] = []
            cursor = len(transitions) - 1
            for expected in reversed(expected_signs):
                while cursor >= 0 and transitions[cursor][1] != expected:
                    cursor -= 1
                if cursor < 0:
                    selected = []
                    break
                selected.append(transitions[cursor][0])
                cursor -= 1
            boundaries = tuple(reversed(selected))
            self._phase_boundary_cache[key] = boundaries
        phase_index = sum(int(boundary) <= int(timestep) for boundary in boundaries)
        return prompts[min(phase_index, len(prompts) - 1)]

    def __len__(self) -> int:
        return len(self.windows)

    def _handle(self, file_index: int) -> h5py.File:
        handle = self._handles.get(file_index)
        if handle is None:
            handle = h5py.File(self.files[file_index], "r", swmr=True)
            self._handles[file_index] = handle
        return handle

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def _images(self, dataset: h5py.Dataset, start: int, stop: int) -> torch.Tensor:
        array = np.asarray(dataset[start:stop], dtype=np.uint8)
        tensor = torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (self.image_size, self.image_size):
            tensor = F.interpolate(
                tensor,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return tensor

    def _left_padded_images(
        self, dataset: h5py.Dataset, start: int, stop: int
    ) -> torch.Tensor:
        read_start = max(start, 0)
        tensor = self._images(dataset, read_start, stop)
        padding = -min(start, 0)
        if padding:
            tensor = torch.cat((tensor[:1].expand(padding, *tensor.shape[1:]), tensor))
        if tensor.shape[0] != self.context_frames:
            raise RuntimeError("context image padding produced the wrong length")
        return tensor

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        window = self.windows[index]
        demo = self._handle(window.file_index)["data"][window.demo_name]
        recovery_supervision = bool(demo.attrs.get("recovery_supervision", False))
        context_start = window.timestep - self.context_frames + 1
        context_stop = window.timestep + 1
        future_start = window.timestep + 1
        future_stop = future_start + self.horizon
        action_start = window.timestep
        action_stop = action_start + self.horizon

        obs = demo["obs"]
        context_rgb = self._left_padded_images(
            obs["agentview_rgb"], context_start, context_stop
        )
        future_rgb = self._images(obs["agentview_rgb"], future_start, future_stop)
        if self.include_wrist:
            context_wrist = self._left_padded_images(
                obs["eye_in_hand_rgb"], context_start, context_stop
            )
            future_wrist = self._images(
                obs["eye_in_hand_rgb"], future_start, future_stop
            )
        else:
            context_wrist = torch.empty(0)
            future_wrist = torch.empty(0)

        if recovery_supervision:
            # A DAgger label is the corrective action for the current policy
            # state.  The evaluator commits one action per request, so repeat
            # that label across the flow horizon instead of pretending labels
            # observed at later policy states form an expert open-loop chunk.
            current_action = np.asarray(
                demo["actions"][action_start : action_start + 1],
                dtype=np.float32,
            ).copy()
            raw_action_array = np.repeat(current_action, self.horizon, axis=0)
        else:
            raw_action_array = np.asarray(
                demo["actions"][action_start:action_stop], dtype=np.float32
            ).copy()
        action_array = (
            raw_action_array
            if self.action_normalizer is None
            else self.action_normalizer.normalize(raw_action_array)
        )
        actions = torch.from_numpy(action_array)
        raw_actions = torch.from_numpy(raw_action_array)
        history_start = max(action_start - self.context_frames, 0)
        history_source = (
            demo["policy_actions"]
            if recovery_supervision and "policy_actions" in demo
            else demo["actions"]
        )
        raw_history = np.asarray(
            history_source[history_start:action_start], dtype=np.float32
        ).copy()
        history_array = (
            raw_history
            if self.action_normalizer is None
            else self.action_normalizer.normalize(raw_history)
        )
        history_padding = self.context_frames - history_array.shape[0]
        if history_padding:
            history_array = np.concatenate(
                (
                    np.zeros((history_padding, 7), dtype=np.float32),
                    history_array,
                ),
                axis=0,
            )
        if history_array.shape != (self.context_frames, 7):
            raise RuntimeError("action history padding produced the wrong shape")
        state_start = max(context_start, 0)
        state_array = np.asarray(
            demo["robot_states"][state_start:context_stop], dtype=np.float32
        ).copy()
        state_padding = -min(context_start, 0)
        if state_padding:
            state_array = np.concatenate(
                (np.repeat(state_array[:1], state_padding, axis=0), state_array), axis=0
            )
        if state_array.shape[0] != self.context_frames:
            raise RuntimeError("context state padding produced the wrong length")
        robot_state = torch.from_numpy(state_array)
        rewards = torch.from_numpy(
            np.asarray(demo["rewards"][future_start:future_stop], dtype=np.float32).copy()
        )
        dones = torch.from_numpy(
            np.asarray(demo["dones"][future_start:future_stop], dtype=np.float32).copy()
        )
        if self.phase_labeler is not None and self.phase_labeler.closed_is_positive:
            gripper_closed = (raw_actions[:, -1] > 0).float()
        else:
            gripper_closed = (raw_actions[:, -1] < 0).float()
        events = torch.stack((rewards, dones, gripper_closed), dim=-1)
        task = self.tasks[window.file_index]
        language_instruction = self._phase_language(
            window.file_index, window.demo_name, demo, window.timestep
        )
        result = {
            "context_rgb": context_rgb,
            "future_rgb": future_rgb,
            "context_wrist": context_wrist,
            "future_wrist": future_wrist,
            "robot_state": robot_state,
            "future_actions": actions,
            "future_actions_raw": raw_actions,
            "action_history": torch.from_numpy(history_array),
            "events": events,
            "language_features": torch.from_numpy(language_features(language_instruction)),
            "instruction": language_instruction,
            "task_instruction": task,
            "source_file": str(self.files[window.file_index]),
            "demo_name": window.demo_name,
            "timestep": window.timestep,
        }
        if self.phase_labeler is not None:
            if action_start == 0:
                previous_gripper = np.concatenate(
                    (
                        raw_action_array[:1, 6],
                        raw_action_array[:-1, 6],
                    )
                ).astype(np.float32, copy=False)
            else:
                previous_gripper = np.asarray(
                    demo["actions"][action_start - 1 : action_stop - 1, 6],
                    dtype=np.float32,
                ).copy()
            result["phase_labels"] = torch.from_numpy(
                self.phase_labeler.label(
                    raw_action_array,
                    previous_gripper,
                    rewards.numpy(),
                    dones.numpy(),
                )
            )
        if self.instruction_tokenizer is not None:
            token_ids, token_mask = self.instruction_tokenizer.encode(language_instruction)
            result["language_tokens"] = torch.from_numpy(token_ids)
            result["language_mask"] = torch.from_numpy(token_mask)
        return result
