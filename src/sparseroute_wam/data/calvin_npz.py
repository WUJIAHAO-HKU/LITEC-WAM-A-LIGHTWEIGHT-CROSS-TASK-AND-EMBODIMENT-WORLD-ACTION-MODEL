"""Direct CALVIN NPZ windows for SparseRoute-WAM experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .libero_hdf5 import ActionNormalizer, InstructionTokenizer, PhaseLabeler


@dataclass(frozen=True)
class CalvinWindow:
    directory: str
    instruction: str
    task: str
    segment_start: int
    segment_end: int
    timestep: int


class CalvinNPZDataset(Dataset):
    """Temporal language windows from official CALVIN per-frame NPZ files."""

    state_dim = 15

    def __init__(
        self,
        root: Path,
        entries: list[dict],
        *,
        action_normalizer: ActionNormalizer,
        phase_labeler: PhaseLabeler,
        instruction_tokenizer: InstructionTokenizer,
        context_frames: int = 5,
        horizon: int = 8,
        image_size: int = 64,
        stride: int = 1,
        max_windows: int | None = None,
    ) -> None:
        self.root = root.resolve()
        self.action_normalizer = action_normalizer
        self.phase_labeler = phase_labeler
        self.instruction_tokenizer = instruction_tokenizer
        self.context_frames = int(context_frames)
        self.horizon = int(horizon)
        self.image_size = int(image_size)
        self.stride = int(stride)
        self.windows: list[CalvinWindow] = []
        for entry in entries:
            start = int(entry["start"])
            end = int(entry["end"])
            first = start + self.context_frames - 1
            last = end - self.horizon + 1
            for timestep in range(first, last, self.stride):
                self.windows.append(
                    CalvinWindow(
                        str(entry["directory"]), str(entry["instruction"]),
                        str(entry["task"]), start, end, timestep,
                    )
                )
                if max_windows is not None and len(self.windows) >= max_windows:
                    break
            if max_windows is not None and len(self.windows) >= max_windows:
                break
        if not self.windows:
            raise ValueError("CALVIN split contains no complete temporal windows")

    @classmethod
    def from_manifest(
        cls, manifest_path: str | Path, *, split: str, **kwargs
    ) -> "CalvinNPZDataset":
        path = Path(manifest_path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != "sparseroute-wam.calvin-manifest.v1":
            raise ValueError("unsupported CALVIN manifest schema")
        entries = [row for row in payload["segments"] if row["split"] == split]
        if not entries:
            raise ValueError(f"CALVIN split is empty: {split}")
        return cls(
            Path(payload["dataset_root"]), entries,
            action_normalizer=ActionNormalizer.from_dict(payload["action_stats"]["train"]),
            phase_labeler=PhaseLabeler.from_dict(payload["phase_contract"]),
            instruction_tokenizer=InstructionTokenizer.from_dict(payload["language_contract"]),
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.windows)

    @lru_cache(maxsize=256)
    def _frame(self, directory: str, index: int) -> dict[str, np.ndarray]:
        path = self.root / directory / f"episode_{index:07d}.npz"
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path)
        with np.load(path) as payload:
            return {key: np.asarray(payload[key]).copy() for key in payload.files}

    def _images(self, frames: list[dict[str, np.ndarray]], key: str) -> torch.Tensor:
        value = np.stack([frame[key] for frame in frames])
        tensor = torch.from_numpy(value).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (self.image_size, self.image_size):
            tensor = F.interpolate(
                tensor, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        return tensor

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        window = self.windows[index]
        context_indices = range(
            window.timestep - self.context_frames + 1, window.timestep + 1
        )
        future_indices = range(
            window.timestep + 1, window.timestep + 1 + self.horizon
        )
        action_indices = range(window.timestep, window.timestep + self.horizon)
        context = [self._frame(window.directory, i) for i in context_indices]
        future = [self._frame(window.directory, i) for i in future_indices]
        action_frames = [self._frame(window.directory, i) for i in action_indices]
        raw = np.stack([frame["rel_actions"] for frame in action_frames]).astype(np.float32)
        normalized = self.action_normalizer.normalize(raw)
        previous = np.asarray(
            [
                self._frame(window.directory, i - 1)["rel_actions"][-1]
                for i in action_indices
            ],
            dtype=np.float32,
        )
        terminal = np.asarray(
            [int(i == window.segment_end) for i in future_indices], dtype=np.float32
        )
        gripper_closed = (raw[:, -1] < 0).astype(np.float32)
        events = np.stack((terminal, terminal, gripper_closed), axis=-1)
        token_ids, token_mask = self.instruction_tokenizer.encode(window.instruction)
        return {
            "context_rgb": self._images(context, "rgb_static"),
            "future_rgb": self._images(future, "rgb_static"),
            "context_wrist": self._images(context, "rgb_gripper"),
            "future_wrist": self._images(future, "rgb_gripper"),
            "robot_state": torch.from_numpy(
                np.stack([frame["robot_obs"] for frame in context]).astype(np.float32)
            ),
            "future_actions": torch.from_numpy(normalized),
            "future_actions_raw": torch.from_numpy(raw),
            "events": torch.from_numpy(events),
            "phase_labels": torch.from_numpy(
                self.phase_labeler.label(raw, previous, terminal, terminal)
            ),
            "language_tokens": torch.from_numpy(token_ids),
            "language_mask": torch.from_numpy(token_mask),
            "instruction": window.instruction,
            "task": window.task,
            "timestep": window.timestep,
        }
