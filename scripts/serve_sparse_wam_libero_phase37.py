#!/usr/bin/env python3
"""TCP policy server that exposes a SparseRoute-WAM checkpoint to LIBERO."""

from __future__ import annotations

import argparse
import hashlib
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
from sparseroute_wam.models import (
    EmbodimentIsolatedSparseRouteWAM,
    RLBenchIsolatedSparseRouteWAM,
    SparseRouteWAM,
)
from sparseroute_wam.utils import GPUMemoryGuard
from latent_feedback import (
    build_from_payload,
    build_world_innovation_from_payload,
    feedback_feature,
    world_innovation_feature,
)


BRIDGE_DIR = Path(
    os.environ.get(
        "WAM_LIBERO_BRIDGE_DIR",
        "/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval",
    )
).resolve()
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))
from protocol import recv_message, send_message  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        senary_task_adapter_checkpoint: Path | None = None,
        senary_task_adapter_instructions: Path | None = None,
        senary_task_adapter_mode: str = "checkpoint_diff",
        runtime_prompt_instructions: Path | None = None,
        runtime_prompt_map: Path | None = None,
        phase_plan_map: Path | None = None,
        retention_adapter_kind: str | None = None,
        retention_adapter_checkpoint: Path | None = None,
        latent_feedback_checkpoint: Path | None = None,
        latent_feedback_mode: str | None = None,
        world_innovation_checkpoint: Path | None = None,
        world_innovation_mode: str | None = None,
        world_innovation_instructions: Path | None = None,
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
        self.latent_feedback_head = None
        self.latent_feedback_mode = latent_feedback_mode
        if latent_feedback_checkpoint is not None:
            feedback_payload = torch.load(
                latent_feedback_checkpoint, map_location="cpu", weights_only=False
            )
            feedback_config = feedback_payload["adapter_config"]
            expected = (
                int(config["hidden"]),
                int(config["horizon"]),
                int(config["action_dim"]),
            )
            actual = tuple(
                int(feedback_config[key])
                for key in ("hidden", "horizon", "action_dim")
            )
            if actual != expected:
                raise ValueError("latent feedback checkpoint architecture mismatch")
            self.latent_feedback_head = build_from_payload(feedback_payload, device)
            if self.latent_feedback_mode is None:
                self.latent_feedback_mode = str(feedback_config["feedback_mode"])
        elif self.latent_feedback_mode is not None:
            raise ValueError("feedback mode requires a latent feedback checkpoint")

        self.world_innovation_head = None
        self.world_innovation_mode = world_innovation_mode
        if world_innovation_checkpoint is not None:
            innovation_payload = torch.load(
                world_innovation_checkpoint, map_location="cpu", weights_only=False
            )
            innovation_config = innovation_payload["adapter_config"]
            expected = (
                int(config["hidden"]),
                int(config["experts"]),
                int(config["horizon"]),
                int(config["action_dim"]),
            )
            actual = tuple(
                int(innovation_config[key])
                for key in ("hidden", "experts", "horizon", "action_dim")
            )
            if actual != expected:
                raise ValueError("world innovation checkpoint architecture mismatch")
            self.world_innovation_head = build_world_innovation_from_payload(
                innovation_payload, device
            )
            if self.world_innovation_mode is None:
                self.world_innovation_mode = str(innovation_config["feedback_mode"])
        elif self.world_innovation_mode is not None:
            raise ValueError("world innovation mode requires a checkpoint")
        self.world_innovation_instructions: set[str] = set()
        if world_innovation_instructions is not None:
            rows = json.loads(world_innovation_instructions.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not all(
                isinstance(row, str) and row.strip() for row in rows
            ):
                raise ValueError("world innovation instructions must be a JSON string list")
            self.world_innovation_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in rows
            }
            if self.world_innovation_head is None:
                raise ValueError("world innovation instructions require a checkpoint")
        if (retention_adapter_kind is None) != (retention_adapter_checkpoint is None):
            raise ValueError(
                "retention adapter kind and checkpoint must be provided together"
            )
        self.retention_adapter_kind = retention_adapter_kind
        self.retention_adapter_checkpoint = retention_adapter_checkpoint
        self.retention_adapter_sha256: str | None = None
        self.retention_wrapper: torch.nn.Module | None = None
        if retention_adapter_checkpoint is not None:
            adapter_payload = torch.load(
                retention_adapter_checkpoint, map_location="cpu", weights_only=False
            )
            base_sha256 = file_sha256(checkpoint_path)
            if adapter_payload.get("base_checkpoint_sha256") != base_sha256:
                raise ValueError(
                    "retention adapter does not reference the served LIBERO checkpoint"
                )
            ei_config = adapter_payload["ei_config"]
            if retention_adapter_kind == "rlbench":
                wrapper = RLBenchIsolatedSparseRouteWAM(
                    self.model,
                    rlbench_tasks=int(ei_config["rlbench_tasks"]),
                    rlbench_state_dim=int(ei_config["rlbench_state_dim"]),
                    latent_action_dim=int(ei_config["latent_action_dim"]),
                    adapter_rank=int(ei_config["adapter_rank"]),
                    phase_classes=int(ei_config["phase_classes"]),
                    spatial_grid_size=int(ei_config.get("spatial_grid_size", 0)),
                    spatial_encoder_kind=str(
                        ei_config.get("spatial_encoder_kind", "flat")
                    ),
                    task_action_rank=int(ei_config.get("task_action_rank", 0)),
                )
            elif retention_adapter_kind == "arx5":
                wrapper = EmbodimentIsolatedSparseRouteWAM(
                    self.model,
                    arx5_tasks=int(ei_config["arx5_tasks"]),
                    arx5_state_dim=int(ei_config["arx5_state_dim"]),
                    latent_action_dim=int(ei_config["latent_action_dim"]),
                    adapter_rank=int(ei_config["adapter_rank"]),
                    phase_classes=int(ei_config["phase_classes"]),
                )
            else:
                raise ValueError("retention adapter kind must be rlbench or arx5")
            wrapper.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
            wrapper.to(device).eval()
            if wrapper.backbone is not self.model:
                raise RuntimeError("retention wrapper did not preserve the served backbone")
            self.retention_wrapper = wrapper
            self.retention_adapter_sha256 = file_sha256(retention_adapter_checkpoint)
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
        if (senary_task_adapter_checkpoint is None) != (senary_task_adapter_instructions is None):
            raise ValueError("senary task adapter checkpoint and instructions must be paired")
        if senary_task_adapter_checkpoint is not None and quinary_task_adapter_checkpoint is None:
            raise ValueError("senary task adapter requires the first five adapters")
        if senary_task_adapter_mode not in {"flow_output", "checkpoint_diff", "isolated_model"}:
            raise ValueError("senary task adapter mode is invalid")
        self.senary_task_adapter_keys: tuple[str, ...] = ()
        self.senary_task_adapter_instructions: set[str] = set()
        self.senary_task_adapter_recovery: dict[str, torch.Tensor] = {}
        self.senary_task_adapter_model: SparseRouteWAM | None = None
        if senary_task_adapter_checkpoint is not None and senary_task_adapter_instructions is not None:
            senary_payload = torch.load(senary_task_adapter_checkpoint, map_location="cpu", weights_only=False)
            senary_config = senary_payload["model_config"]
            if any(architecture_value(senary_config, key) != architecture_value(config, key) for key in architecture_keys):
                raise ValueError("senary task adapter checkpoint model config mismatch")
            senary_state = senary_payload["model"]
            model_state = self.model.state_dict()
            if senary_task_adapter_mode == "isolated_model":
                self.senary_task_adapter_model, _ = build_model(senary_payload)
            elif senary_task_adapter_mode == "checkpoint_diff":
                base_checkpoint_state = checkpoint["model"]
                if set(senary_state) != set(base_checkpoint_state):
                    raise ValueError("senary task adapter checkpoint state keys mismatch")
                self.senary_task_adapter_keys = tuple(
                    key for key in base_checkpoint_state
                    if not torch.equal(base_checkpoint_state[key], senary_state[key])
                )
            else:
                self.senary_task_adapter_keys = ("action_flow.net.4.weight", "action_flow.net.4.bias")
            if senary_task_adapter_mode != "isolated_model" and not self.senary_task_adapter_keys:
                raise ValueError("senary task adapter has no parameter differences")
            for key in self.senary_task_adapter_keys:
                if key not in senary_state or key not in model_state:
                    raise ValueError(f"senary task adapter parameter is missing: {key}")
                if senary_state[key].shape != model_state[key].shape:
                    raise ValueError(f"senary task adapter shape mismatch: {key}")
                self.task_adapter_base.setdefault(key, model_state[key].detach().clone())
                self.senary_task_adapter_recovery[key] = senary_state[key].to(
                    device=device, dtype=model_state[key].dtype
                ).detach().clone()
            senary_raw = json.loads(senary_task_adapter_instructions.read_text(encoding="utf-8"))
            if not isinstance(senary_raw, list) or not all(isinstance(row, str) and row.strip() for row in senary_raw):
                raise ValueError("senary task adapter instructions must be a string list")
            self.senary_task_adapter_instructions = {
                " ".join(row.lower().replace("_", " ").split()) for row in senary_raw
            }
            # The later adapter slots are initialized below in this legacy loader.
            # Their frozen instruction manifests are disjoint; check the slots that
            # already exist here and let reset routing retain its normal precedence.
            prior = self.task_adapter_instructions | self.secondary_task_adapter_instructions
            overlap = prior & self.senary_task_adapter_instructions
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
        self.phase_plans: dict[str, list[dict[str, str]]] = {}
        if phase_plan_map is not None:
            raw_plans = json.loads(phase_plan_map.read_text(encoding="utf-8"))
            if not isinstance(raw_plans, dict):
                raise ValueError("phase plan map must be a JSON object")
            for instruction, rows in raw_plans.items():
                if not isinstance(instruction, str) or not isinstance(rows, list) or not rows:
                    raise ValueError("phase plan entries must be non-empty lists")
                normalized_task = " ".join(instruction.lower().replace("_", " ").split())
                checked: list[dict[str, str]] = []
                expected_role = "grasp"
                for row in rows:
                    if not isinstance(row, dict) or set(row) != {"role", "instruction"}:
                        raise ValueError("phase plan rows require exact role/instruction keys")
                    role = str(row["role"])
                    sub_instruction = str(row["instruction"]).strip()
                    if role not in {"grasp", "place"} or role != expected_role or not sub_instruction:
                        raise ValueError("phase plans must alternate grasp/place from grasp")
                    checked.append({"role": role, "instruction": sub_instruction})
                    expected_role = "place" if role == "grasp" else "grasp"
                self.phase_plans[normalized_task] = checked
        self.active_phase_plan: list[dict[str, str]] = []
        self.phase_idx = 0
        self.phase_enter_action_call = 0
        self.phase_evidence_streak = 0
        self.empty_grasp_streak = 0
        self.grasp_retry_count = 0
        self.last_emitted_gripper = -1.0
        self.phase_changed = False
        self.transition_event: str | None = None
        self.previous_gripper_opening: float | None = None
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
        elif normalized_instruction in self.senary_task_adapter_instructions:
            selected_adapter = "senary"
        self.active_action_samples = self.action_samples_overrides.get(
            normalized_instruction, self.action_samples
        )
        self.runtime_prompt_active = (
            normalized_instruction in self.runtime_prompt_instructions
            or normalized_instruction in self.runtime_prompt_map
        )
        self.active_phase_plan = self.phase_plans.get(normalized_instruction, [])
        self.phase_idx = 0
        self.phase_enter_action_call = 0
        self.phase_evidence_streak = 0
        self.empty_grasp_streak = 0
        self.grasp_retry_count = 0
        self.last_emitted_gripper = -1.0
        self.phase_changed = False
        self.transition_event = None
        self.previous_gripper_opening = None
        self.active_language_instruction = (
            self.active_phase_plan[0]["instruction"]
            if self.active_phase_plan else self.instruction
        )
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
                    else self.senary_task_adapter_recovery
                    if selected_adapter == "senary"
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
            "phase_controller_active": bool(self.active_phase_plan),
            "phase_idx": self.phase_idx,
            "sub_instruction": self.active_language_instruction,
        }

    def _advance_phase_from_observation(self, gripper_qpos: np.ndarray) -> None:
        """Advance a compound task using only proprioception and prior action.

        Successful grasps leave a non-zero finger separation around the object;
        empty closes collapse near zero.  Releases are confirmed only after the
        fingers reopen.  Two consecutive observations provide hysteresis.
        """
        self.phase_changed = False
        self.transition_event = None
        if not self.active_phase_plan or self.phase_idx >= len(self.active_phase_plan):
            return
        role = self.active_phase_plan[self.phase_idx]["role"]
        opening = abs(float(gripper_qpos[0] - gripper_qpos[1]))
        opening_stable = bool(
            self.previous_gripper_opening is not None
            and abs(opening - self.previous_gripper_opening) <= 0.002
        )
        self.previous_gripper_opening = opening
        dwell = self.action_calls - self.phase_enter_action_call
        if role == "grasp":
            empty_grasp = (
                self.last_emitted_gripper > 0.0
                and opening <= 0.006
                and dwell >= 20
                and opening_stable
            )
            self.empty_grasp_streak = (
                self.empty_grasp_streak + 1 if empty_grasp else 0
            )
            if self.empty_grasp_streak >= 3:
                # An empty close is observable from proprioception alone.  Begin
                # another open approach window and discard actions sampled for
                # the failed grasp; no simulator contact/object pose is used.
                self.phase_enter_action_call = self.action_calls
                self.phase_evidence_streak = 0
                self.empty_grasp_streak = 0
                self.grasp_retry_count += 1
                self.phase_changed = True
                self.transition_event = "proprioceptive_empty_grasp_retry"
                self.cached_actions.clear()
                return
            evidence = (
                self.last_emitted_gripper > 0.0
                and 0.012 <= opening <= 0.064
                and dwell >= 20
                and opening_stable
            )
            event = "proprioceptive_grasp_confirmed"
        else:
            self.empty_grasp_streak = 0
            evidence = (
                self.last_emitted_gripper < 0.0
                and opening >= 0.068
                and dwell >= 4
                and opening_stable
            )
            event = "proprioceptive_release_confirmed"
        self.phase_evidence_streak = self.phase_evidence_streak + 1 if evidence else 0
        if self.phase_evidence_streak < 3 or self.phase_idx + 1 >= len(self.active_phase_plan):
            return
        self.phase_idx += 1
        self.phase_enter_action_call = self.action_calls
        self.phase_evidence_streak = 0
        self.phase_changed = True
        self.transition_event = event
        self.active_language_instruction = self.active_phase_plan[self.phase_idx]["instruction"]
        # A new semantic phase must not consume actions sampled for the old one.
        self.cached_actions.clear()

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
        if self.runtime_prompt_active and not self.active_phase_plan:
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
        self._advance_phase_from_observation(gripper_qpos)
        self.images.append(self._image(focus))
        if self.use_wrist:
            self.wrist_images.append(self._image(wrist))
        self.states.append(torch.from_numpy(np.concatenate((gripper_qpos, ee_pose))).to(self.device))
        sampled_new_chunk = not self.cached_actions
        world_innovation_active = bool(
            self.world_innovation_head is not None
            and (
                not self.world_innovation_instructions
                or self.normalized_instruction in self.world_innovation_instructions
            )
        )
        world_innovation_norm = 0.0
        world_delta_norm = 0.0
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
                def sample_model(
                    model: SparseRouteWAM,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                    return sampled_model, routed, encoded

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
                    else self.senary_task_adapter_model
                    if self.task_adapter_name == "senary" and self.senary_task_adapter_model is not None
                    else self.model
                )
                sampled, routed_context, encoded_context = sample_model(active_model)
                if self.latent_feedback_head is not None:
                    imagined = feedback_feature(
                        active_model,
                        encoded_context,
                        sampled,
                        str(self.latent_feedback_mode),
                    )
                    sampled = self.latent_feedback_head(
                        encoded_context, imagined, sampled
                    )
                if world_innovation_active:
                    innovation = world_innovation_feature(
                        active_model,
                        encoded_context,
                        sampled,
                        str(self.world_innovation_mode),
                    )
                    world_innovation_norm = float(
                        innovation.float().norm(dim=-1).mean().item()
                    )
                    corrected_sampled = self.world_innovation_head(innovation, sampled)
                    world_delta_norm = float(
                        (corrected_sampled - sampled).float().norm().item()
                    )
                    sampled = corrected_sampled
                if self.ensemble_model is not None:
                    secondary, _, _ = sample_model(self.ensemble_model)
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
        phase_grasp_open_guard = bool(
            self.active_phase_plan
            and self.active_phase_plan[self.phase_idx]["role"] == "grasp"
            and self.action_calls - self.phase_enter_action_call < 20
        )
        minimum_open_guard_applied = (
            self.action_calls < self.minimum_open_calls or phase_grasp_open_guard
        )
        if minimum_open_guard_applied:
            normalized = normalized.copy()
            normalized[6] = -1.0
        self.action_history.append(normalized.astype(np.float32, copy=True))
        action = normalized.copy()
        action[:6] = normalized[:6] * self.std + self.mean
        action[:6] = np.clip(action[:6], self.minimum, self.maximum)
        action[6] = -1.0 if normalized[6] < 0.0 else 1.0
        self.last_emitted_gripper = float(action[6])
        self.action_calls += 1
        return {
            "ok": True,
            "action": action.astype(np.float32).tolist(),
            "phase_idx": self.phase_idx,
            "phase_name": (
                f"{self.active_phase_plan[self.phase_idx]['role']}_{self.phase_idx}"
                if self.active_phase_plan else ""
            ),
            "phase_changed": self.phase_changed,
            "transition_event": self.transition_event,
            "sub_instruction": self.active_language_instruction,
            "focus_prompt": self.active_language_instruction,
            "diagnostics": {
                "action_call": self.action_calls,
                "flow_steps": self.flow_steps,
                "context_size": len(self.images),
                "gripper_inference_mode": self.gripper_inference_mode,
                "gripper_auxiliary": self.gripper_aux_model is not None,
                "minimum_open_calls": self.minimum_open_calls,
                "minimum_open_guard_applied": minimum_open_guard_applied,
                "phase_grasp_open_guard": phase_grasp_open_guard,
                "gripper_override_applied": bool(use_classifier),
                "action_commit_steps": self.action_commit_steps,
                "action_samples": self.action_samples,
                "language_instruction": self.active_language_instruction,
                "phase_controller_active": bool(self.active_phase_plan),
                "phase_idx": self.phase_idx,
                "phase_role": (
                    self.active_phase_plan[self.phase_idx]["role"]
                    if self.active_phase_plan else ""
                ),
                "phase_evidence_streak": self.phase_evidence_streak,
                "empty_grasp_streak": self.empty_grasp_streak,
                "grasp_retry_count": self.grasp_retry_count,
                "gripper_opening": abs(float(gripper_qpos[0] - gripper_qpos[1])),
                "action_aggregation": self.action_aggregation,
                "ensemble_models": 1 + int(self.ensemble_model is not None),
                "ensemble_secondary_weight": self.ensemble_secondary_weight,
                "latent_feedback": self.latent_feedback_head is not None,
                "latent_feedback_mode": self.latent_feedback_mode,
                "world_innovation": self.world_innovation_head is not None,
                "world_innovation_mode": self.world_innovation_mode,
                "world_innovation_active": world_innovation_active,
                "world_innovation_norm": world_innovation_norm,
                "world_delta_norm": world_delta_norm,
                "sampled_new_chunk": sampled_new_chunk,
                "cached_actions_remaining": len(self.cached_actions),
                "retention_adapter_kind": self.retention_adapter_kind,
                "retention_adapter_checkpoint_sha256": self.retention_adapter_sha256,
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
    parser.add_argument("--senary-task-adapter-checkpoint", type=Path)
    parser.add_argument("--senary-task-adapter-instructions", type=Path)
    parser.add_argument(
        "--senary-task-adapter-mode",
        choices=("flow_output", "checkpoint_diff", "isolated_model"),
        default="checkpoint_diff",
    )
    parser.add_argument("--runtime-prompt-instructions", type=Path)
    parser.add_argument("--runtime-prompt-map", type=Path)
    parser.add_argument("--phase-plan-map", type=Path)
    parser.add_argument(
        "--retention-adapter-kind", choices=("rlbench", "arx5")
    )
    parser.add_argument("--retention-adapter-checkpoint", type=Path)
    parser.add_argument("--latent-feedback-checkpoint", type=Path)
    parser.add_argument(
        "--latent-feedback-mode",
        choices=("latent", "zero", "shuffled"),
        default=None,
    )
    parser.add_argument("--world-innovation-checkpoint", type=Path)
    parser.add_argument(
        "--world-innovation-mode",
        choices=("latent", "zero", "shuffled"),
        default=None,
    )
    parser.add_argument(
        "--world-innovation-instructions",
        type=Path,
        help="Optional JSON list restricting causal world correction to routed tasks.",
    )
    parser.add_argument(
        "--dynamics-top-k-override",
        type=int,
        default=None,
        help=(
            "Inference-only expert-count override. Use the full expert count "
            "for a checkpoint-identical dense-routing ablation."
        ),
    )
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
        if args.senary_task_adapter_checkpoint is None
        else args.senary_task_adapter_checkpoint.resolve(),
        None
        if args.senary_task_adapter_instructions is None
        else args.senary_task_adapter_instructions.resolve(),
        args.senary_task_adapter_mode,
        None
        if args.runtime_prompt_instructions is None
        else args.runtime_prompt_instructions.resolve(),
        None if args.runtime_prompt_map is None else args.runtime_prompt_map.resolve(),
        None if args.phase_plan_map is None else args.phase_plan_map.resolve(),
        args.retention_adapter_kind,
        None
        if args.retention_adapter_checkpoint is None
        else args.retention_adapter_checkpoint.resolve(),
        None
        if args.latent_feedback_checkpoint is None
        else args.latent_feedback_checkpoint.resolve(),
        args.latent_feedback_mode,
        None
        if args.world_innovation_checkpoint is None
        else args.world_innovation_checkpoint.resolve(),
        args.world_innovation_mode,
        None
        if args.world_innovation_instructions is None
        else args.world_innovation_instructions.resolve(),
    )
    if args.dynamics_top_k_override is not None:
        expert_count = int(policy.model.dynamics.expert_count)
        if not 1 <= args.dynamics_top_k_override <= expert_count:
            raise ValueError(
                "dynamics top-k override must be between 1 and "
                f"{expert_count}, got {args.dynamics_top_k_override}"
            )
        policy.model.dynamics.top_k = int(args.dynamics_top_k_override)
    memory = guard.check("server_ready")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(
        json.dumps(
            {
                "ready": True,
                "host": args.host,
                "port": args.port,
                "device": str(device),
                "memory": memory,
                "retention_adapter_kind": policy.retention_adapter_kind,
                "retention_adapter_checkpoint_sha256": policy.retention_adapter_sha256,
                "dynamics_top_k": int(policy.model.dynamics.top_k),
                "dynamics_experts": int(policy.model.dynamics.expert_count),
                "latent_feedback_mode": policy.latent_feedback_mode,
                "world_innovation_mode": policy.world_innovation_mode,
                "world_innovation_instruction_count": len(
                    policy.world_innovation_instructions
                ),
            }
        ),
        flush=True,
    )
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
                        response = {
                            "ok": True,
                            "ready": True,
                            "retention_adapter_kind": policy.retention_adapter_kind,
                            "retention_adapter_checkpoint_sha256": (
                                policy.retention_adapter_sha256
                            ),
                        }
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
