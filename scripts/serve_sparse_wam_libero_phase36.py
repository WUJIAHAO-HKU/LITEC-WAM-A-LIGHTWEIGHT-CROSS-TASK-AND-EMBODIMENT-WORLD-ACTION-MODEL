#!/usr/bin/env python3
"""TCP policy server that exposes a SparseRoute-WAM checkpoint to LIBERO."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sparseroute_wam.data import InstructionTokenizer
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.utils import GPUMemoryGuard


BRIDGE_DIR = Path(
    os.environ.get(
        "WAM_LIBERO_BRIDGE_DIR",
        "/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval",
    )
).resolve()
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))
from protocol import recv_message, send_message  # noqa: E402


class WAMPolicy:
    def __init__(
        self,
        checkpoint_path: Path,
        manifest_path: Path,
        device: torch.device,
        flow_steps: int,
        gripper_inference_mode: str = "full",
        gripper_aux_checkpoint: Path | None = None,
        minimum_open_calls: int = 0,
        action_commit_steps: int = 1,
        action_samples: int = 1,
        action_aggregation: str = "mean",
        ensemble_checkpoint: Path | None = None,
        ensemble_secondary_weight: float = 0.5,
        task_adapter_checkpoint: Path | None = None,
        task_adapter_instructions: Path | None = None,
        task_adapter_mode: str = "flow_output",
        action_samples_overrides: Path | None = None,
        secondary_task_adapter_checkpoint: Path | None = None,
        secondary_task_adapter_instructions: Path | None = None,
        secondary_task_adapter_mode: str = "checkpoint_diff",
        tertiary_task_adapter_checkpoint: Path | None = None,
        tertiary_task_adapter_instructions: Path | None = None,
        tertiary_task_adapter_mode: str = "checkpoint_diff",
        quaternary_task_adapter_checkpoint: Path | None = None,
        quaternary_task_adapter_instructions: Path | None = None,
        quaternary_task_adapter_mode: str = "checkpoint_diff",
        quinary_task_adapter_checkpoint: Path | None = None,
        quinary_task_adapter_instructions: Path | None = None,
        quinary_task_adapter_mode: str = "checkpoint_diff",
        runtime_prompt_instructions: Path | None = None,
        runtime_prompt_map: Path | None = None,
    ) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = checkpoint["model_config"]

        def build_model(payload: dict) -> tuple[SparseRouteWAM, dict]:
            model_config = payload["model_config"]
            model = SparseRouteWAM(
                context_frames=int(model_config["context_frames"]),
                horizon=int(model_config["horizon"]),
                action_dim=int(model_config["action_dim"]),
                hidden=int(model_config["hidden"]),
                experts=int(model_config["experts"]),
                top_k=int(model_config["top_k"]),
                capacity_factor=float(model_config.get("capacity_factor", 3.0)),
                dispatch_mode=str(model_config.get("dispatch_mode", "dense_reference")),
                language_mode=str(model_config.get("language_mode", "hash")),
                language_vocab_size=model_config.get("language_vocab_size"),
                use_wrist=bool(model_config.get("use_wrist", False)),
                state_dim=int(model_config.get("state_dim", 9)),
                action_route_conditioning=bool(
                    model_config.get("action_route_conditioning", False)
                ),
                gripper_classifier=bool(model_config.get("gripper_classifier", False)),
                action_history_conditioning=bool(
                    model_config.get("action_history_conditioning", False)
                ),
            ).to(device)
            model.load_compatible_state_dict(payload["model"], strict=True)
            model.eval()
            return model, model_config

        self.model, config = build_model(checkpoint)
        self.ensemble_model: SparseRouteWAM | None = None
        if ensemble_checkpoint is not None:
            ensemble_payload = torch.load(
                ensemble_checkpoint, map_location="cpu", weights_only=False
            )
            self.ensemble_model, ensemble_config = build_model(ensemble_payload)
            if ensemble_config != config:
                raise ValueError("ensemble checkpoint model config mismatch")
        if not 0.0 <= ensemble_secondary_weight <= 1.0:
            raise ValueError("ensemble secondary weight must be in [0, 1]")
        self.ensemble_secondary_weight = float(ensemble_secondary_weight)
        if (task_adapter_checkpoint is None) != (task_adapter_instructions is None):
            raise ValueError("task adapter checkpoint and instruction file must be provided together")
        if task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("task adapter mode must be flow_output, checkpoint_diff, or isolated_model")
        self.task_adapter_keys: tuple[str, ...] = (
            "action_flow.net.4.weight", "action_flow.net.4.bias"
        )
        self.task_adapter_instructions: set[str] = set()
        self.task_adapter_base: dict[str, torch.Tensor] = {}
        self.task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.task_adapter_model: SparseRouteWAM | None = None
        self.task_adapter_active = False
        self.task_adapter_name: str | None = None
        if task_adapter_checkpoint is not None and task_adapter_instructions is not None:
            adapter_payload = torch.load(
                task_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            adapter_config = adapter_payload["model_config"]
            architecture_defaults = {
                "capacity_factor": 3.0,
                "dispatch_mode": "dense_reference",
                "language_mode": "hash",
                "language_vocab_size": None,
                "use_wrist": False,
                "state_dim": 9,
                "action_route_conditioning": False,
                "gripper_classifier": False,
                "action_history_conditioning": False,
            }
            architecture_keys = (
                "context_frames", "horizon", "action_dim", "hidden", "experts", "top_k",
                *architecture_defaults,
            )
            def architecture_value(source: dict, key: str):
                return source.get(key, architecture_defaults.get(key))
            if any(
                architecture_value(adapter_config, key) != architecture_value(config, key)
                for key in architecture_keys
            ):
                raise ValueError("task adapter checkpoint model config mismatch")
            adapter_state = adapter_payload["model"]
            model_state = self.model.state_dict()
            if task_adapter_mode == "isolated_model":
                self.task_adapter_model, _ = build_model(adapter_payload)
                self.task_adapter_keys = ()
            else:
                if task_adapter_mode == "checkpoint_diff":
                    base_checkpoint_state = checkpoint["model"]
                    if set(adapter_state) != set(base_checkpoint_state):
                        raise ValueError("task adapter checkpoint state keys mismatch")
                    self.task_adapter_keys = tuple(
                        key
                        for key in base_checkpoint_state
                        if not torch.equal(base_checkpoint_state[key], adapter_state[key])
                    )
                    if not self.task_adapter_keys:
                        raise ValueError("task adapter checkpoint has no parameter differences")
                for key in self.task_adapter_keys:
                    if key not in adapter_state or key not in model_state:
                        raise ValueError(f"task adapter parameter is missing: {key}")
                    if adapter_state[key].shape != model_state[key].shape:
                        raise ValueError(f"task adapter parameter shape mismatch: {key}")
                    self.task_adapter_base[key] = model_state[key].detach().clone()
                    self.task_adapter_recovery[key] = adapter_state[key].to(
                        device=device, dtype=model_state[key].dtype
                    ).detach().clone()
            raw_instructions = json.loads(task_adapter_instructions.read_text(encoding="utf-8"))
            if not isinstance(raw_instructions, list) or not all(
                isinstance(row, str) and row.strip() for row in raw_instructions
            ):
                raise ValueError("task adapter instructions must be a non-empty JSON string list")
            self.task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in raw_instructions
            }
        if (secondary_task_adapter_checkpoint is None) != (
            secondary_task_adapter_instructions is None
        ):
            raise ValueError("secondary task adapter checkpoint and instructions must be paired")
        if secondary_task_adapter_checkpoint is not None and task_adapter_checkpoint is None:
            raise ValueError("secondary task adapter requires a primary task adapter")
        if secondary_task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("secondary task adapter mode is invalid")
        self.secondary_task_adapter_keys: tuple[str, ...] = ()
        self.secondary_task_adapter_instructions: set[str] = set()
        self.secondary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.secondary_task_adapter_model: SparseRouteWAM | None = None
        if (
            secondary_task_adapter_checkpoint is not None
            and secondary_task_adapter_instructions is not None
        ):
            secondary_payload = torch.load(
                secondary_task_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            secondary_config = secondary_payload["model_config"]
            if any(
                architecture_value(secondary_config, key) != architecture_value(config, key)
                for key in architecture_keys
            ):
                raise ValueError("secondary task adapter checkpoint model config mismatch")
            secondary_state = secondary_payload["model"]
            model_state = self.model.state_dict()
            if secondary_task_adapter_mode == "isolated_model":
                self.secondary_task_adapter_model, _ = build_model(secondary_payload)
                self.secondary_task_adapter_keys = ()
            elif secondary_task_adapter_mode == "checkpoint_diff":
                base_checkpoint_state = checkpoint["model"]
                if set(secondary_state) != set(base_checkpoint_state):
                    raise ValueError("secondary task adapter checkpoint state keys mismatch")
                self.secondary_task_adapter_keys = tuple(
                    key for key in base_checkpoint_state
                    if not torch.equal(base_checkpoint_state[key], secondary_state[key])
                )
            else:
                self.secondary_task_adapter_keys = (
                    "action_flow.net.4.weight", "action_flow.net.4.bias"
                )
            if secondary_task_adapter_mode != "isolated_model" and not self.secondary_task_adapter_keys:
                raise ValueError("secondary task adapter has no parameter differences")
            for key in self.secondary_task_adapter_keys:
                if key not in secondary_state or key not in model_state:
                    raise ValueError(f"secondary task adapter parameter is missing: {key}")
                if secondary_state[key].shape != model_state[key].shape:
                    raise ValueError(f"secondary task adapter shape mismatch: {key}")
                self.task_adapter_base.setdefault(key, model_state[key].detach().clone())
                self.secondary_task_adapter_recovery[key] = secondary_state[key].to(
                    device=device, dtype=model_state[key].dtype
                ).detach().clone()
            secondary_raw = json.loads(
                secondary_task_adapter_instructions.read_text(encoding="utf-8")
            )
            if not isinstance(secondary_raw, list) or not all(
                isinstance(row, str) and row.strip() for row in secondary_raw
            ):
                raise ValueError("secondary task adapter instructions must be a string list")
            self.secondary_task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in secondary_raw
            }
            overlap = self.task_adapter_instructions & self.secondary_task_adapter_instructions
            if overlap:
                raise ValueError(f"task adapter instruction overlap: {sorted(overlap)}")
        # Define the tertiary route before validating the quaternary route.
        # The full tertiary checkpoint is loaded immediately after this block.
        self.tertiary_task_adapter_keys: tuple[str, ...] = ()
        self.tertiary_task_adapter_instructions: set[str] = set()
        self.tertiary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.tertiary_task_adapter_model: SparseRouteWAM | None = None
        if (quaternary_task_adapter_checkpoint is None) != (
            quaternary_task_adapter_instructions is None
        ):
            raise ValueError("quaternary task adapter checkpoint and instructions must be paired")
        if quaternary_task_adapter_checkpoint is not None and tertiary_task_adapter_checkpoint is None:
            raise ValueError("quaternary task adapter requires the first three adapters")
        if quaternary_task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("quaternary task adapter mode is invalid")
        self.quaternary_task_adapter_keys: tuple[str, ...] = ()
        self.quaternary_task_adapter_instructions: set[str] = set()
        self.quaternary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.quaternary_task_adapter_model: SparseRouteWAM | None = None
        if (
            quaternary_task_adapter_checkpoint is not None
            and quaternary_task_adapter_instructions is not None
        ):
            quaternary_payload = torch.load(
                quaternary_task_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            quaternary_config = quaternary_payload["model_config"]
            if any(
                architecture_value(quaternary_config, key) != architecture_value(config, key)
                for key in architecture_keys
            ):
                raise ValueError("quaternary task adapter checkpoint model config mismatch")
            quaternary_state = quaternary_payload["model"]
            model_state = self.model.state_dict()
            if quaternary_task_adapter_mode == "isolated_model":
                self.quaternary_task_adapter_model, _ = build_model(quaternary_payload)
            elif quaternary_task_adapter_mode == "checkpoint_diff":
                base_checkpoint_state = checkpoint["model"]
                if set(quaternary_state) != set(base_checkpoint_state):
                    raise ValueError("quaternary task adapter checkpoint state keys mismatch")
                self.quaternary_task_adapter_keys = tuple(
                    key for key in base_checkpoint_state
                    if not torch.equal(base_checkpoint_state[key], quaternary_state[key])
                )
            else:
                self.quaternary_task_adapter_keys = (
                    "action_flow.net.4.weight", "action_flow.net.4.bias"
                )
            if quaternary_task_adapter_mode != "isolated_model" and not self.quaternary_task_adapter_keys:
                raise ValueError("quaternary task adapter has no parameter differences")
            for key in self.quaternary_task_adapter_keys:
                if key not in quaternary_state or key not in model_state:
                    raise ValueError(f"quaternary task adapter parameter is missing: {key}")
                if quaternary_state[key].shape != model_state[key].shape:
                    raise ValueError(f"quaternary task adapter shape mismatch: {key}")
                self.task_adapter_base.setdefault(key, model_state[key].detach().clone())
                self.quaternary_task_adapter_recovery[key] = quaternary_state[key].to(
                    device=device, dtype=model_state[key].dtype
                ).detach().clone()
            quaternary_raw = json.loads(
                quaternary_task_adapter_instructions.read_text(encoding="utf-8")
            )
            if not isinstance(quaternary_raw, list) or not all(
                isinstance(row, str) and row.strip() for row in quaternary_raw
            ):
                raise ValueError("quaternary task adapter instructions must be a string list")
            self.quaternary_task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in quaternary_raw
            }
            prior = (
                self.task_adapter_instructions
                | self.secondary_task_adapter_instructions
                | self.tertiary_task_adapter_instructions
            )
            overlap = prior & self.quaternary_task_adapter_instructions
            if overlap:
                raise ValueError(f"task adapter instruction overlap: {sorted(overlap)}")
        if (tertiary_task_adapter_checkpoint is None) != (
            tertiary_task_adapter_instructions is None
        ):
            raise ValueError("tertiary task adapter checkpoint and instructions must be paired")
        if tertiary_task_adapter_checkpoint is not None and secondary_task_adapter_checkpoint is None:
            raise ValueError("tertiary task adapter requires primary and secondary adapters")
        if tertiary_task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("tertiary task adapter mode is invalid")
        self.tertiary_task_adapter_keys: tuple[str, ...] = ()
        self.tertiary_task_adapter_instructions: set[str] = set()
        self.tertiary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.tertiary_task_adapter_model: SparseRouteWAM | None = None
        if (
            tertiary_task_adapter_checkpoint is not None
            and tertiary_task_adapter_instructions is not None
        ):
            tertiary_payload = torch.load(
                tertiary_task_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            tertiary_config = tertiary_payload["model_config"]
            if any(
                architecture_value(tertiary_config, key) != architecture_value(config, key)
                for key in architecture_keys
            ):
                raise ValueError("tertiary task adapter checkpoint model config mismatch")
            tertiary_state = tertiary_payload["model"]
            model_state = self.model.state_dict()
            if tertiary_task_adapter_mode == "isolated_model":
                self.tertiary_task_adapter_model, _ = build_model(tertiary_payload)
            elif tertiary_task_adapter_mode == "checkpoint_diff":
                base_checkpoint_state = checkpoint["model"]
                if set(tertiary_state) != set(base_checkpoint_state):
                    raise ValueError("tertiary task adapter checkpoint state keys mismatch")
                self.tertiary_task_adapter_keys = tuple(
                    key for key in base_checkpoint_state
                    if not torch.equal(base_checkpoint_state[key], tertiary_state[key])
                )
            else:
                self.tertiary_task_adapter_keys = (
                    "action_flow.net.4.weight", "action_flow.net.4.bias"
                )
            if tertiary_task_adapter_mode != "isolated_model" and not self.tertiary_task_adapter_keys:
                raise ValueError("tertiary task adapter has no parameter differences")
            for key in self.tertiary_task_adapter_keys:
                if key not in tertiary_state or key not in model_state:
                    raise ValueError(f"tertiary task adapter parameter is missing: {key}")
                if tertiary_state[key].shape != model_state[key].shape:
                    raise ValueError(f"tertiary task adapter shape mismatch: {key}")
                self.task_adapter_base.setdefault(key, model_state[key].detach().clone())
                self.tertiary_task_adapter_recovery[key] = tertiary_state[key].to(
                    device=device, dtype=model_state[key].dtype
                ).detach().clone()
            tertiary_raw = json.loads(
                tertiary_task_adapter_instructions.read_text(encoding="utf-8")
            )
            if not isinstance(tertiary_raw, list) or not all(
                isinstance(row, str) and row.strip() for row in tertiary_raw
            ):
                raise ValueError("tertiary task adapter instructions must be a string list")
            self.tertiary_task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in tertiary_raw
            }
            prior = self.task_adapter_instructions | self.secondary_task_adapter_instructions
            overlap = prior & self.tertiary_task_adapter_instructions
            if overlap:
                raise ValueError(f"task adapter instruction overlap: {sorted(overlap)}")
        if (quinary_task_adapter_checkpoint is None) != (
            quinary_task_adapter_instructions is None
        ):
            raise ValueError("quinary task adapter checkpoint and instructions must be paired")
        if quinary_task_adapter_checkpoint is not None and quaternary_task_adapter_checkpoint is None:
            raise ValueError("quinary task adapter requires the first four adapters")
        if quinary_task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("quinary task adapter mode is invalid")
        self.quinary_task_adapter_keys: tuple[str, ...] = ()
        self.quinary_task_adapter_instructions: set[str] = set()
        self.quinary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.quinary_task_adapter_model: SparseRouteWAM | None = None
        if (
            quinary_task_adapter_checkpoint is not None
            and quinary_task_adapter_instructions is not None
        ):
            quinary_payload = torch.load(
                quinary_task_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            quinary_config = quinary_payload["model_config"]
            if any(
                architecture_value(quinary_config, key) != architecture_value(config, key)
                for key in architecture_keys
            ):
                raise ValueError("quinary task adapter checkpoint model config mismatch")
            quinary_state = quinary_payload["model"]
            model_state = self.model.state_dict()
            if quinary_task_adapter_mode == "isolated_model":
                self.quinary_task_adapter_model, _ = build_model(quinary_payload)
            elif quinary_task_adapter_mode == "checkpoint_diff":
                base_checkpoint_state = checkpoint["model"]
                if set(quinary_state) != set(base_checkpoint_state):
                    raise ValueError("quinary task adapter checkpoint state keys mismatch")
                self.quinary_task_adapter_keys = tuple(
                    key for key in base_checkpoint_state
                    if not torch.equal(base_checkpoint_state[key], quinary_state[key])
                )
            else:
                self.quinary_task_adapter_keys = (
                    "action_flow.net.4.weight", "action_flow.net.4.bias"
                )
            if quinary_task_adapter_mode != "isolated_model" and not self.quinary_task_adapter_keys:
                raise ValueError("quinary task adapter has no parameter differences")
            for key in self.quinary_task_adapter_keys:
                if key not in quinary_state or key not in model_state:
                    raise ValueError(f"quinary task adapter parameter is missing: {key}")
                if quinary_state[key].shape != model_state[key].shape:
                    raise ValueError(f"quinary task adapter shape mismatch: {key}")
                self.task_adapter_base.setdefault(key, model_state[key].detach().clone())
                self.quinary_task_adapter_recovery[key] = quinary_state[key].to(
                    device=device, dtype=model_state[key].dtype
                ).detach().clone()
            quinary_raw = json.loads(
                quinary_task_adapter_instructions.read_text(encoding="utf-8")
            )
            if not isinstance(quinary_raw, list) or not all(
                isinstance(row, str) and row.strip() for row in quinary_raw
            ):
                raise ValueError("quinary task adapter instructions must be a string list")
            self.quinary_task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in quinary_raw
            }
            prior = (
                self.task_adapter_instructions
                | self.secondary_task_adapter_instructions
                | self.tertiary_task_adapter_instructions
                | self.quaternary_task_adapter_instructions
            )
            overlap = prior & self.quinary_task_adapter_instructions
            if overlap:
                raise ValueError(f"task adapter instruction overlap: {sorted(overlap)}")
        self.gripper_aux_model: SparseRouteWAM | None = None
        if gripper_aux_checkpoint is not None:
            auxiliary = torch.load(
                gripper_aux_checkpoint, map_location="cpu", weights_only=False
            )
            self.gripper_aux_model, auxiliary_config = build_model(auxiliary)
            compatibility_keys = (
                "context_frames",
                "horizon",
                "action_dim",
                "language_mode",
                "language_vocab_size",
                "use_wrist",
                "state_dim",
            )
            if any(config.get(key) != auxiliary_config.get(key) for key in compatibility_keys):
                raise ValueError("gripper auxiliary checkpoint is context-incompatible")
            if self.gripper_aux_model.gripper_head is None:
                raise ValueError("gripper auxiliary checkpoint has no classifier")
        self.device = device
        self.flow_steps = int(flow_steps)
        if gripper_inference_mode not in {"full", "initial_only", "flow"}:
            raise ValueError(f"unsupported gripper inference mode: {gripper_inference_mode}")
        if (
            gripper_inference_mode != "flow"
            and self.model.gripper_head is None
            and self.gripper_aux_model is None
        ):
            raise ValueError("gripper override requires a classifier checkpoint")
        self.gripper_inference_mode = gripper_inference_mode
        if minimum_open_calls < 0:
            raise ValueError("minimum open calls must be non-negative")
        self.minimum_open_calls = int(minimum_open_calls)
        self.context_frames = int(config["context_frames"])
        self.horizon = int(config["horizon"])
        if action_commit_steps < 1 or action_commit_steps > self.horizon:
            raise ValueError("action commit steps must be in [1, horizon]")
        if action_samples < 1:
            raise ValueError("action samples must be positive")
        if action_aggregation not in {"mean", "median"}:
            raise ValueError("action aggregation must be mean or median")
        self.action_commit_steps = int(action_commit_steps)
        self.action_samples = int(action_samples)
        self.action_samples_overrides: dict[str, int] = {}
        if action_samples_overrides is not None:
            raw_overrides = json.loads(action_samples_overrides.read_text(encoding="utf-8"))
            if not isinstance(raw_overrides, dict) or not all(
                isinstance(key, str)
                and key.strip()
                and isinstance(value, int)
                and not isinstance(value, bool)
                and value > 0
                for key, value in raw_overrides.items()
            ):
                raise ValueError("action sample overrides must map instructions to positive integers")
            self.action_samples_overrides = {
                " ".join(key.lower().replace("_", " ").split()): int(value)
                for key, value in raw_overrides.items()
            }
        self.active_action_samples = self.action_samples
        self.runtime_prompt_instructions: set[str] = set()
        if runtime_prompt_instructions is not None:
            runtime_rows = json.loads(runtime_prompt_instructions.read_text(encoding="utf-8"))
            if not isinstance(runtime_rows, list) or not all(
                isinstance(row, str) and row.strip() for row in runtime_rows
            ):
                raise ValueError("runtime prompt instructions must be a JSON string list")
            self.runtime_prompt_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in runtime_rows
            }
        self.runtime_prompt_active = False
        self.runtime_prompt_map: dict[str, dict[str, str]] = {}
        if runtime_prompt_map is not None:
            raw_map = json.loads(runtime_prompt_map.read_text(encoding="utf-8"))
            if not isinstance(raw_map, dict):
                raise ValueError("runtime prompt map must be a JSON object")
            for instruction, prompt_rows in raw_map.items():
                if not isinstance(instruction, str) or not isinstance(prompt_rows, dict):
                    raise ValueError("runtime prompt map entries are invalid")
                normalized_task = " ".join(instruction.lower().replace("_", " ").split())
                normalized_rows: dict[str, str] = {}
                for prompt, sub_instruction in prompt_rows.items():
                    if not all(
                        isinstance(value, str) and value.strip()
                        for value in (prompt, sub_instruction)
                    ):
                        raise ValueError("runtime prompt map values must be non-empty strings")
                    normalized_prompt = " ".join(prompt.lower().replace("_", " ").split())
                    normalized_rows[normalized_prompt] = sub_instruction.strip()
                self.runtime_prompt_map[normalized_task] = normalized_rows
        self.active_language_instruction = ""
        self.normalized_instruction = ""
        self.action_aggregation = action_aggregation
        self.language_mode = str(config.get("language_mode", "hash"))
        self.use_wrist = bool(config.get("use_wrist", False))
        self.tokenizer = (
            InstructionTokenizer.from_dict(manifest["language_contract"])
            if self.language_mode == "tokens"
            else None
        )
        train_stats = manifest["action_stats"]["train"]
        self.mean = np.asarray(train_stats["continuous_mean"], dtype=np.float32)
        self.std = np.asarray(train_stats["continuous_std"], dtype=np.float32)
        self.minimum = np.asarray(train_stats["continuous_min"], dtype=np.float32)
        self.maximum = np.asarray(train_stats["continuous_max"], dtype=np.float32)
        self.images: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.wrist_images: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.states: deque[torch.Tensor] = deque(maxlen=self.context_frames)
        self.action_history: deque[np.ndarray] = deque(maxlen=self.context_frames)
        self.instruction = ""
        self.episode_seed = 0
        self.action_calls = 0
        self.cached_actions: deque[tuple[np.ndarray, bool]] = deque()

    def reset(self, instruction: str, seed: int | None) -> dict:
        self.images.clear()
        self.wrist_images.clear()
        self.states.clear()
        self.action_history.clear()
        self.cached_actions.clear()
        self.instruction = str(instruction)
        normalized_instruction = " ".join(
            self.instruction.lower().replace("_", " ").split()
        )
        self.normalized_instruction = normalized_instruction
        selected_adapter = None
        if normalized_instruction in self.task_adapter_instructions:
            selected_adapter = "primary"
        elif normalized_instruction in self.secondary_task_adapter_instructions:
            selected_adapter = "secondary"
        elif normalized_instruction in self.tertiary_task_adapter_instructions:
            selected_adapter = "tertiary"
        elif normalized_instruction in self.quaternary_task_adapter_instructions:
            selected_adapter = "quaternary"
        elif normalized_instruction in self.quinary_task_adapter_instructions:
            selected_adapter = "quinary"
        self.active_action_samples = self.action_samples_overrides.get(
            normalized_instruction, self.action_samples
        )
        self.runtime_prompt_active = (
            normalized_instruction in self.runtime_prompt_instructions
            or normalized_instruction in self.runtime_prompt_map
        )
        self.active_language_instruction = self.instruction
        if self.task_adapter_base and selected_adapter != self.task_adapter_name:
            model_state = self.model.state_dict()
            with torch.no_grad():
                for key, value in self.task_adapter_base.items():
                    model_state[key].copy_(value)
                source = (
                    self.task_adapter_recovery
                    if selected_adapter == "primary"
                    else self.secondary_task_adapter_recovery
                    if selected_adapter == "secondary"
                    else self.tertiary_task_adapter_recovery
                    if selected_adapter == "tertiary"
                    else self.quaternary_task_adapter_recovery
                    if selected_adapter == "quaternary"
                    else self.quinary_task_adapter_recovery
                    if selected_adapter == "quinary"
                    else {}
                )
                for key, value in source.items():
                    model_state[key].copy_(value)
        self.task_adapter_name = selected_adapter
        self.task_adapter_active = selected_adapter is not None
        self.episode_seed = int(seed or 0)
        self.action_calls = 0
        torch.manual_seed(self.episode_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.episode_seed)
        return {
            "ok": True,
            "seed": self.episode_seed,
            "task_adapter_active": self.task_adapter_active,
            "task_adapter_name": self.task_adapter_name,
            "action_samples": self.active_action_samples,
            "runtime_prompt_active": self.runtime_prompt_active,
        }

    def _image(self, array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
        tensor = tensor.permute(2, 0, 1).float() / 127.5 - 1.0
        if tensor.shape[-2:] != (64, 64):
            tensor = F.interpolate(
                tensor[None], size=(64, 64), mode="bilinear", align_corners=False
            )[0]
        return tensor

    def _language(self) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.language_mode == "tokens":
            if self.tokenizer is None:
                raise RuntimeError("tokenizer is unavailable")
            ids, mask = self.tokenizer.encode(self.active_language_instruction)
            return (
                None,
                torch.from_numpy(ids)[None].to(self.device),
                torch.from_numpy(mask)[None].to(self.device),
            )
        from sparseroute_wam.data.libero_hdf5 import language_features

        features = torch.from_numpy(language_features(self.active_language_instruction))[None].to(self.device)
        return features, None, None

    def act(self, payload: dict, images: dict[str, np.ndarray]) -> dict:
        if self.runtime_prompt_active:
            prompt = str(payload.get("prompt") or "").strip()
            normalized_prompt = " ".join(prompt.lower().replace("_", " ").split())
            mapped = self.runtime_prompt_map.get(self.normalized_instruction, {}).get(
                normalized_prompt
            )
            self.active_language_instruction = mapped or prompt or self.instruction
        focus = images.get("focus")
        if focus is None:
            raise ValueError("focus image is required")
        wrist = images.get("wrist")
        if self.use_wrist and wrist is None:
            raise ValueError("dual-view checkpoint requires wrist image")
        gripper_qpos = np.asarray(payload.get("gripper_qpos"), dtype=np.float32)
        ee_pose = np.asarray(payload.get("ee_pose"), dtype=np.float32)
        if gripper_qpos.shape != (2,) or ee_pose.shape != (7,):
            raise ValueError("WAM requires exact gripper_qpos[2] and ee_pose[7]")
        self.images.append(self._image(focus))
        if self.use_wrist:
            self.wrist_images.append(self._image(wrist))
        self.states.append(torch.from_numpy(np.concatenate((gripper_qpos, ee_pose))).to(self.device))
        sampled_new_chunk = not self.cached_actions
        if self.cached_actions:
            normalized, use_classifier = self.cached_actions.popleft()
        else:
            padded_images = list(self.images)
            padded_states = list(self.states)
            padded_wrist = list(self.wrist_images)
            while len(padded_images) < self.context_frames:
                padded_images.insert(0, padded_images[0])
                padded_states.insert(0, padded_states[0])
                if self.use_wrist:
                    padded_wrist.insert(0, padded_wrist[0])
            language_features, language_tokens, language_mask = self._language()
            padded_action_history = list(self.action_history)
            while len(padded_action_history) < self.context_frames:
                padded_action_history.insert(0, np.zeros(7, dtype=np.float32))
            action_history_batch = torch.from_numpy(
                np.stack(padded_action_history).astype(np.float32, copy=False)
            )[None].to(self.device)
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                image_batch = torch.stack(padded_images)[None]
                state_batch = torch.stack(padded_states)[None]
                wrist_batch = torch.stack(padded_wrist)[None] if self.use_wrist else None
                def sample_model(model: SparseRouteWAM) -> tuple[torch.Tensor, torch.Tensor]:
                    encoded = model.encode_context(
                        image_batch,
                        state_batch,
                        language_features,
                        language_tokens,
                        language_mask,
                        wrist_batch,
                        action_history_batch,
                    )
                    routed = model.action_context(encoded)
                    trajectories = [
                        model.action_flow.sample(routed, steps=self.flow_steps)
                        for _ in range(self.active_action_samples)
                    ]
                    sampled_model = trajectories[0]
                    if len(trajectories) > 1:
                        stacked = torch.stack(trajectories, dim=0)
                        sampled_model = (
                            stacked.mean(dim=0)
                            if self.action_aggregation == "mean"
                            else stacked.median(dim=0).values
                        )
                    return sampled_model, routed

                active_model = (
                    self.task_adapter_model
                    if self.task_adapter_name == "primary" and self.task_adapter_model is not None
                    else self.secondary_task_adapter_model
                    if self.task_adapter_name == "secondary" and self.secondary_task_adapter_model is not None
                    else self.tertiary_task_adapter_model
                    if self.task_adapter_name == "tertiary" and self.tertiary_task_adapter_model is not None
                    else self.quaternary_task_adapter_model
                    if self.task_adapter_name == "quaternary" and self.quaternary_task_adapter_model is not None
                    else self.quinary_task_adapter_model
                    if self.task_adapter_name == "quinary" and self.quinary_task_adapter_model is not None
                    else self.model
                )
                sampled, routed_context = sample_model(active_model)
                if self.ensemble_model is not None:
                    secondary, _ = sample_model(self.ensemble_model)
                    weight = self.ensemble_secondary_weight
                    sampled = (1.0 - weight) * sampled + weight * secondary
                use_classifier = self.gripper_inference_mode == "full" or (
                    self.gripper_inference_mode == "initial_only"
                    and len(self.images) < self.context_frames
                )
                if use_classifier:
                    classifier_model = self.gripper_aux_model or active_model
                    if classifier_model.gripper_head is None:
                        raise RuntimeError("gripper classifier is unavailable")
                    classifier_context = routed_context
                    if self.gripper_aux_model is not None:
                        auxiliary_context = classifier_model.encode_context(
                            image_batch,
                            state_batch,
                            language_features,
                            language_tokens,
                            language_mask,
                            wrist_batch,
                            action_history_batch,
                        )
                        classifier_context = classifier_model.action_context(auxiliary_context)
                    logits = classifier_model.gripper_head(classifier_context)
                    sampled = sampled.clone()
                    sampled[..., 6] = torch.where(
                        logits > 0,
                        torch.ones_like(logits),
                        -torch.ones_like(logits),
                    )
                committed = sampled[0, : self.action_commit_steps].float().cpu().numpy()
            normalized = committed[0]
            for cached in committed[1:]:
                self.cached_actions.append((cached.copy(), bool(use_classifier)))
        minimum_open_guard_applied = self.action_calls < self.minimum_open_calls
        if minimum_open_guard_applied:
            normalized = normalized.copy()
            normalized[6] = -1.0
        self.action_history.append(normalized.astype(np.float32, copy=True))
        action = normalized.copy()
        action[:6] = normalized[:6] * self.std + self.mean
        action[:6] = np.clip(action[:6], self.minimum, self.maximum)
        action[6] = -1.0 if normalized[6] < 0.0 else 1.0
        self.action_calls += 1
        return {
            "ok": True,
            "action": action.astype(np.float32).tolist(),
            "diagnostics": {
                "action_call": self.action_calls,
                "flow_steps": self.flow_steps,
                "context_size": len(self.images),
                "gripper_inference_mode": self.gripper_inference_mode,
                "gripper_auxiliary": self.gripper_aux_model is not None,
                "minimum_open_calls": self.minimum_open_calls,
                "minimum_open_guard_applied": minimum_open_guard_applied,
                "gripper_override_applied": bool(use_classifier),
                "action_commit_steps": self.action_commit_steps,
                "action_samples": self.action_samples,
                "language_instruction": self.active_language_instruction,
                "action_aggregation": self.action_aggregation,
                "ensemble_models": 1 + int(self.ensemble_model is not None),
                "ensemble_secondary_weight": self.ensemble_secondary_weight,
                "sampled_new_chunk": sampled_new_chunk,
                "cached_actions_remaining": len(self.cached_actions),
                "continuous_clip_count": int(
                    np.count_nonzero(
                        (normalized[:6] * self.std + self.mean < self.minimum)
                        | (normalized[:6] * self.std + self.mean > self.maximum)
                    )
                ),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12700)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument(
        "--gripper-inference-mode",
        choices=("full", "initial_only", "flow"),
        default="full",
    )
    parser.add_argument("--gripper-aux-checkpoint", type=Path)
    parser.add_argument("--minimum-open-calls", type=int, default=0)
    parser.add_argument("--action-commit-steps", type=int, default=1)
    parser.add_argument("--action-samples", type=int, default=1)
    parser.add_argument("--action-aggregation", choices=("mean", "median"), default="mean")
    parser.add_argument("--ensemble-checkpoint", type=Path)
    parser.add_argument("--ensemble-secondary-weight", type=float, default=0.5)
    parser.add_argument("--task-adapter-checkpoint", type=Path)
    parser.add_argument("--task-adapter-instructions", type=Path)
    parser.add_argument(
        "--task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="flow_output",
    )
    parser.add_argument("--action-samples-overrides", type=Path)
    parser.add_argument("--secondary-task-adapter-checkpoint", type=Path)
    parser.add_argument("--secondary-task-adapter-instructions", type=Path)
    parser.add_argument(
        "--secondary-task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="checkpoint_diff",
    )
    parser.add_argument("--tertiary-task-adapter-checkpoint", type=Path)
    parser.add_argument("--tertiary-task-adapter-instructions", type=Path)
    parser.add_argument(
        "--tertiary-task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="checkpoint_diff",
    )
    parser.add_argument("--quaternary-task-adapter-checkpoint", type=Path)
    parser.add_argument("--quaternary-task-adapter-instructions", type=Path)
    parser.add_argument(
        "--quaternary-task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="checkpoint_diff",
    )
    parser.add_argument("--quinary-task-adapter-checkpoint", type=Path)
    parser.add_argument("--quinary-task-adapter-instructions", type=Path)
    parser.add_argument(
        "--quinary-task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="checkpoint_diff",
    )
    parser.add_argument("--runtime-prompt-instructions", type=Path)
    parser.add_argument("--runtime-prompt-map", type=Path)
    parser.add_argument("--deterministic-inference", action="store_true")
    parser.add_argument("--memory-cap-gib", type=float, default=50.0)
    args = parser.parse_args()
    if args.flow_steps < 1:
        raise ValueError("flow steps must be positive")
    if args.deterministic_inference:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = GPUMemoryGuard(
        cap_gib=args.memory_cap_gib,
        warning_gib=min(48.0, args.memory_cap_gib - 1.0),
    )
    guard.configure()
    policy = WAMPolicy(
        args.checkpoint.resolve(),
        args.manifest.resolve(),
        device,
        args.flow_steps,
        args.gripper_inference_mode,
        None if args.gripper_aux_checkpoint is None else args.gripper_aux_checkpoint.resolve(),
        args.minimum_open_calls,
        args.action_commit_steps,
        args.action_samples,
        args.action_aggregation,
        None if args.ensemble_checkpoint is None else args.ensemble_checkpoint.resolve(),
        args.ensemble_secondary_weight,
        None
        if args.task_adapter_checkpoint is None
        else args.task_adapter_checkpoint.resolve(),
        None
        if args.task_adapter_instructions is None
        else args.task_adapter_instructions.resolve(),
        args.task_adapter_mode,
        None
        if args.action_samples_overrides is None
        else args.action_samples_overrides.resolve(),
        None
        if args.secondary_task_adapter_checkpoint is None
        else args.secondary_task_adapter_checkpoint.resolve(),
        None
        if args.secondary_task_adapter_instructions is None
        else args.secondary_task_adapter_instructions.resolve(),
        args.secondary_task_adapter_mode,
        None
        if args.tertiary_task_adapter_checkpoint is None
        else args.tertiary_task_adapter_checkpoint.resolve(),
        None
        if args.tertiary_task_adapter_instructions is None
        else args.tertiary_task_adapter_instructions.resolve(),
        args.tertiary_task_adapter_mode,
        None
        if args.quaternary_task_adapter_checkpoint is None
        else args.quaternary_task_adapter_checkpoint.resolve(),
        None
        if args.quaternary_task_adapter_instructions is None
        else args.quaternary_task_adapter_instructions.resolve(),
        args.quaternary_task_adapter_mode,
        None
        if args.quinary_task_adapter_checkpoint is None
        else args.quinary_task_adapter_checkpoint.resolve(),
        None
        if args.quinary_task_adapter_instructions is None
        else args.quinary_task_adapter_instructions.resolve(),
        args.quinary_task_adapter_mode,
        None
        if args.runtime_prompt_instructions is None
        else args.runtime_prompt_instructions.resolve(),
        None if args.runtime_prompt_map is None else args.runtime_prompt_map.resolve(),
    )
    memory = guard.check("server_ready")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(json.dumps({"ready": True, "host": args.host, "port": args.port, "device": str(device), "memory": memory}), flush=True)
    while True:
        connection, _ = server.accept()
        with connection:
            while True:
                try:
                    payload, images = recv_message(connection)
                except ConnectionError:
                    break
                try:
                    command = payload.get("cmd")
                    if command == "ping":
                        response = {"ok": True, "ready": True}
                    elif command == "reset":
                        response = policy.reset(payload.get("instruction", ""), payload.get("seed"))
                    elif command == "act":
                        response = policy.act(payload, images)
                    else:
                        response = {"ok": False, "error": f"unknown command: {command}"}
                except Exception as exc:
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                send_message(connection, response)


if __name__ == "__main__":
    main()
