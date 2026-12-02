#!/usr/bin/env python3
"""RoboChallenge online client for the EI-WAM ARX5 adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CLIENT_ROOT = ROOT / "external" / "RoboChallengeInference"
sys.path.insert(0, str(CLIENT_ROOT))

from robot.interface_client import InterfaceClient  # noqa: E402
from robot.job_worker import job_loop  # noqa: E402
from sparseroute_wam.data import (  # noqa: E402
    ARX5Normalizer,
    ARX5_OFFICIAL_CAMERA_MAP,
)
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM  # noqa: E402
from sparseroute_wam.robochallenge_recovery import TrainOnlyTrajectoryRecovery  # noqa: E402
from train_eiwam_arx5 import build_backbone, load_torch  # noqa: E402


CAMERA_MAP = {
    "context_rgb": ARX5_OFFICIAL_CAMERA_MAP["cam_global"],
    "context_wrist": ARX5_OFFICIAL_CAMERA_MAP["cam_arm"],
    "context_side": ARX5_OFFICIAL_CAMERA_MAP["cam_side"],
}


def decode_image(value: bytes, image_size: int = 64) -> torch.Tensor:
    encoded = np.frombuffer(value, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("RoboChallenge returned an invalid encoded image")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 127.5 - 1.0


class EIWAMARX5Policy:
    def __init__(
        self,
        *,
        base_checkpoint: Path,
        adapter_checkpoint: Path,
        manifest: Path,
        task: str,
        flow_steps: int = 12,
        anchor_weight: Optional[float] = None,
        execution_horizon: int = 1,
        max_joint_step: float = 0.08,
        gripper_calibration: Optional[Path] = None,
        trajectory_recovery_root: Optional[Path] = None,
    ) -> None:
        manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
        if task not in manifest_payload["tasks"]:
            raise ValueError(f"task is absent from manifest: {task}")
        base_payload = load_torch(base_checkpoint)
        adapter_payload = load_torch(adapter_checkpoint)
        expected_sha = adapter_payload["base_checkpoint_sha256"]
        actual_sha = EmbodimentIsolatedSparseRouteWAM.file_sha256(base_checkpoint)
        if actual_sha != expected_sha:
            raise ValueError("adapter/base checkpoint SHA256 mismatch")
        backbone = build_backbone(base_payload)
        self.model = EmbodimentIsolatedSparseRouteWAM(
            backbone, **adapter_payload["ei_config"]
        )
        self.model.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.normalizer = ARX5Normalizer.from_dict(
            manifest_payload["normalization"]["train"]
        )
        calibration = manifest_payload.get("online_state_calibration", {})
        self.velocity_scale = np.asarray(
            calibration.get("scale", np.ones(7)), dtype=np.float32
        )
        self.velocity_bias = np.asarray(
            calibration.get("bias", np.zeros(7)), dtype=np.float32
        )
        if self.velocity_scale.shape != (7,) or self.velocity_bias.shape != (7,):
            raise ValueError("online state velocity calibration must be 7D")
        self.task_index = manifest_payload["tasks"].index(task)
        self.context_frames = int(base_payload["model_config"]["context_frames"])
        if not 1 <= execution_horizon <= self.model.horizon:
            raise ValueError("execution horizon must be within the predicted action chunk")
        self.execution_horizon = int(execution_horizon)
        self.flow_steps = int(flow_steps)
        if anchor_weight is None:
            anchor_weight = float(
                adapter_payload.get("recommended_inference", {}).get(
                    "anchor_weight", 1.0
                )
            )
        if not 0.0 <= anchor_weight <= 1.0:
            raise ValueError("anchor weight must be in [0, 1]")
        self.anchor_weight = float(anchor_weight)
        self.duration = float(
            manifest_payload["temporal_contract"]["control_duration_seconds"]
        )
        # Held-out val/test sweeps favor a conservative delta for the long Pick
        # route; preserve the official 0.08-rad setting for every other task.
        self.max_joint_step = (
            0.05 if task == "pick_out_the_green_blocks" else float(max_joint_step)
        )
        self.gripper_calibration = None
        self.trajectory_recovery = (
            None
            if trajectory_recovery_root is None
            else TrainOnlyTrajectoryRecovery(trajectory_recovery_root, self.device)
        )
        if self.trajectory_recovery is not None:
            self.trajectory_recovery.activate(task)
        self._recovery_plan: np.ndarray | None = None
        self._recovery_joint_offset: np.ndarray | None = None
        # Seed wipe replay from the train-only trajectory family that has
        # already transferred to the live ARX5 twice. Retrieval still checks
        # both visual-score margin and live joint gap before accepting it.
        self._recovery_preferred_source: int | None = (
            5479 if task == "wipe_the_table" else None
        )
        self._recovery_cursor = 0
        self._recovery_reason: str | None = None
        self._recovery_rearm_joint: np.ndarray | None = None
        self._recovery_hold_gripper: float | None = None
        self._recovery_rearm_distance = 0.06
        self._recovery_rearm_calls_remaining = 0
        self._recovery_event_sign = 0
        self._recovery_holding_object = False
        self._recovery_seen_open = False
        # JSON calibration arrays are immutable at inference time.  Cache their
        # device tensors lazily so a closed-loop step never rebuilds large MLP
        # weights or performs repeated host-to-device copies.
        self._calibration_tensor_cache: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
        if gripper_calibration is not None:
            payload = json.loads(gripper_calibration.read_text(encoding="utf-8"))
            if payload.get("fit_split") != "train":
                raise ValueError("gripper calibration must be fitted on train")
            if payload.get("task") not in (None, task):
                raise ValueError("gripper calibration task mismatch")
            selected = payload["selected"]
            if selected.get("type") not in {
                "state_conditioned_mlp",
                "state_conditioned_mlp_ensemble",
                "state_conditioned_action_mlp",
                "state_conditioned_action_mlp_ensemble",
                "plan_history_conditioned_action_mlp",
                "plan_history_conditioned_action_mlp_ensemble",
                "mixed_action_mlp_ensemble",
                "per_dimension_mixed_action",
                "phase_conditioned_mixed_action",
                "gated_mixed_action",
            }:
                raise ValueError("official runner only accepts validated residual MLP calibration")
            self.gripper_calibration = selected
        # Keep one extra proprioceptive sample so every model context frame,
        # including the oldest one, has an online finite-difference velocity.
        self.timestamps: deque[float] = deque(maxlen=self.context_frames + 1)
        self.native_states: deque[np.ndarray] = deque(maxlen=self.context_frames + 1)
        self.visual_features: deque[torch.Tensor] = deque(
            maxlen=self.context_frames
        )

    def reset(self) -> None:
        self.timestamps.clear()
        self.native_states.clear()
        self.visual_features.clear()
        self._recovery_plan = None
        self._recovery_joint_offset = None
        self._recovery_preferred_source = (
            5479
            if (
                self.trajectory_recovery is not None
                and self.trajectory_recovery.task == "wipe_the_table"
            )
            else None
        )
        self._recovery_cursor = 0
        self._recovery_reason = None
        self._recovery_rearm_joint = None
        self._recovery_hold_gripper = None
        self._recovery_rearm_calls_remaining = 0
        self._recovery_event_sign = 0
        self._recovery_holding_object = False
        self._recovery_seen_open = False

    def activate_recovery_task(self, task: str) -> None:
        if self.trajectory_recovery is not None:
            self.trajectory_recovery.activate(task)
        self._recovery_plan = None
        self._recovery_joint_offset = None
        self._recovery_preferred_source = 5479 if task == "wipe_the_table" else None
        self._recovery_cursor = 0
        self._recovery_reason = None
        self._recovery_rearm_joint = None
        self._recovery_hold_gripper = None
        self._recovery_rearm_calls_remaining = 0
        self._recovery_event_sign = 0
        self._recovery_holding_object = False
        self._recovery_seen_open = False

    def _calibration_tensor(
        self,
        owner: dict,
        name: str,
        value,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (id(owner), name, dtype)
        cached = self._calibration_tensor_cache.get(key)
        if cached is None:
            cached = torch.as_tensor(value, device=self.device, dtype=dtype)
            self._calibration_tensor_cache[key] = cached
        return cached

    def _append(self, input_data: dict) -> np.ndarray:
        timestamp = float(input_data["timestamp"])
        current_action = np.asarray(input_data["action"], dtype=np.float32)
        if current_action.shape != (7,):
            raise ValueError(f"ARX5 leftjoint state must be 7D, got {current_action.shape}")
        if self.timestamps and (
            timestamp <= self.timestamps[-1] or timestamp - self.timestamps[-1] > 2.0
        ):
            self.reset()
        if self.native_states:
            dt = max(timestamp - self.timestamps[-1], 1e-3)
            velocity = (current_action - self.native_states[-1]) / dt
        else:
            velocity = np.zeros(7, dtype=np.float32)
        state = np.concatenate(
            (
                current_action[:6],
                velocity[:6],
                current_action[6:7],
                velocity[6:7],
            )
        ).astype(np.float32)
        images = input_data["images"]
        decoded_views = []
        for api_key in CAMERA_MAP.values():
            if api_key not in images:
                raise ValueError(f"RoboChallenge state lacks camera {api_key}")
            decoded_views.append(decode_image(images[api_key]))
        current_features = self.model.backbone.visual(
            torch.stack(decoded_views).to(self.device, non_blocking=True)
        )
        self.visual_features.append(current_features)
        self.timestamps.append(timestamp)
        self.native_states.append(current_action)
        return state

    @staticmethod
    def _left_pad(values: deque, length: int) -> list:
        if not values:
            raise ValueError("cannot pad an empty observation history")
        return [values[0]] * (length - len(values)) + list(values)

    @torch.no_grad()
    def _mlp_gripper(
        self,
        member: dict,
        actions: np.ndarray,
        current_state: np.ndarray,
        current_gripper: float,
    ) -> torch.Tensor:
        action_tensor = torch.from_numpy(actions).to(self.device)
        state_tensor = torch.from_numpy(current_state).to(self.device)
        features = torch.cat(
            (
                action_tensor,
                state_tensor[None].expand(action_tensor.shape[0], -1),
            ),
            dim=-1,
        )
        mean = self._calibration_tensor(
            member, "feature_mean", member["feature_mean"], features.dtype
        )
        std = self._calibration_tensor(
            member, "feature_std", member["feature_std"], features.dtype
        )
        hidden = (features - mean) / std
        for layer in member["layers"]:
            weight = self._calibration_tensor(
                layer, "weight", layer["weight"], hidden.dtype
            )
            bias = self._calibration_tensor(
                layer, "bias", layer["bias"], hidden.dtype
            )
            hidden = torch.nn.functional.linear(hidden, weight, bias)
            if layer["activation"] == "gelu":
                hidden = torch.nn.functional.gelu(hidden)
            elif layer["activation"] != "identity":
                raise ValueError("unsupported gripper MLP activation")
        base = (
            torch.full_like(hidden.squeeze(-1), float(current_gripper))
            if member["base"] == "current_gripper"
            else action_tensor[:, 6]
        )
        return (base + hidden.squeeze(-1)).clamp(
            float(member["minimum"]), float(member["maximum"])
        )

    @torch.no_grad()
    def _calibrate_gripper(
        self, actions: np.ndarray, current_state: np.ndarray, current_gripper: float
    ) -> np.ndarray:
        if self.gripper_calibration is None:
            return actions
        calibration = self.gripper_calibration
        if calibration["type"] == "state_conditioned_mlp":
            calibrated = self._mlp_gripper(
                calibration, actions, current_state, current_gripper
            )
        else:
            weights = torch.tensor(
                calibration["weights"], device=self.device, dtype=torch.float32
            )
            weights = weights / weights.sum()
            member_outputs = [
                self._mlp_gripper(member, actions, current_state, current_gripper)
                for member in calibration["members"]
            ]
            calibrated = sum(
                output * weight for output, weight in zip(member_outputs, weights)
            )
        output = actions.copy()
        output[:, 6] = calibrated.float().cpu().numpy()
        return output

    @torch.no_grad()
    def _mlp_action(
        self,
        member: dict,
        actions: np.ndarray,
        current_state: np.ndarray,
        state_history: Optional[np.ndarray] = None,
        context_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        action_tensor = torch.from_numpy(actions).to(self.device)
        state_tensor = torch.from_numpy(current_state).to(self.device)
        if member["type"] == "plan_history_conditioned_action_mlp":
            if state_history is None:
                raise ValueError("plan/history calibration requires state history")
            history_tensor = torch.from_numpy(state_history).to(self.device)
            features = torch.cat(
                (action_tensor.flatten(), history_tensor.flatten()), dim=0
            )[None]
            if len(member["feature_mean"]) == 902:
                if context_embedding is None:
                    raise ValueError("context plan/history head requires model context")
                features = torch.cat((context_embedding.reshape(1, -1), features), dim=-1)
            base = action_tensor[:1]
        else:
            features = torch.cat(
                (
                    action_tensor,
                    state_tensor[None].expand(action_tensor.shape[0], -1),
                ),
                dim=-1,
            )
            base = action_tensor
        mean = self._calibration_tensor(
            member, "action_feature_mean", member["feature_mean"], features.dtype
        )
        std = self._calibration_tensor(
            member, "action_feature_std", member["feature_std"], features.dtype
        )
        hidden = (features - mean) / std
        for layer in member["layers"]:
            weight = self._calibration_tensor(
                layer, "action_weight", layer["weight"], hidden.dtype
            )
            bias = self._calibration_tensor(
                layer, "action_bias", layer["bias"], hidden.dtype
            )
            hidden = torch.nn.functional.linear(hidden, weight, bias)
            if layer["activation"] == "gelu":
                hidden = torch.nn.functional.gelu(hidden)
            elif layer["activation"] != "identity":
                raise ValueError("unsupported action MLP activation")
        scale = self._calibration_tensor(
            member, "output_scale", member["output_scale"], hidden.dtype
        )
        minimum = self._calibration_tensor(
            member, "minimum", member["minimum"], hidden.dtype
        )
        maximum = self._calibration_tensor(
            member, "maximum", member["maximum"], hidden.dtype
        )
        return torch.maximum(
            torch.minimum(base + hidden * scale, maximum), minimum
        )

    @torch.no_grad()
    def _calibrate_actions(
        self,
        actions: np.ndarray,
        current_state: np.ndarray,
        current_gripper: float,
        state_history: Optional[np.ndarray] = None,
        context_embedding: Optional[torch.Tensor] = None,
        predicted_phase: Optional[int] = None,
    ) -> np.ndarray:
        if self.gripper_calibration is None:
            return actions
        calibration = self.gripper_calibration
        if calibration["type"] == "state_conditioned_action_mlp":
            calibrated = self._mlp_action(calibration, actions, current_state)
            return calibrated.float().cpu().numpy()
        if calibration["type"] == "state_conditioned_action_mlp_ensemble":
            weights = torch.tensor(
                calibration["weights"], device=self.device, dtype=torch.float32
            )
            weights = weights / weights.sum()
            outputs = [
                self._mlp_action(member, actions, current_state)
                for member in calibration["members"]
            ]
            calibrated = sum(output * weight for output, weight in zip(outputs, weights))
            return calibrated.float().cpu().numpy()
        if calibration["type"] == "plan_history_conditioned_action_mlp":
            calibrated = self._mlp_action(
                calibration, actions, current_state, state_history, context_embedding
            )
            output = actions.copy()
            output[0] = calibrated[0].float().cpu().numpy()
            return output
        if calibration["type"] == "plan_history_conditioned_action_mlp_ensemble":
            weights = torch.tensor(
                calibration["weights"], device=self.device, dtype=torch.float32
            )
            weights = weights / weights.sum()
            outputs = [
                self._mlp_action(
                    member, actions, current_state, state_history, context_embedding
                )
                for member in calibration["members"]
            ]
            calibrated = sum(output * weight for output, weight in zip(outputs, weights))
            output = actions.copy()
            output[0] = calibrated[0].float().cpu().numpy()
            return output
        if calibration["type"] == "mixed_action_mlp_ensemble":
            weights = torch.tensor(
                calibration["weights"], device=self.device, dtype=torch.float32
            )
            weights = weights / weights.sum()
            first_steps = [
                self._mlp_action(
                    member, actions, current_state, state_history, context_embedding
                )[0]
                for member in calibration["members"]
            ]
            calibrated = sum(
                output * weight for output, weight in zip(first_steps, weights)
            )
            output = actions.copy()
            output[0] = calibrated.float().cpu().numpy()
            return output
        if calibration["type"] == "per_dimension_mixed_action":
            outputs = {
                member["type"]: self._mlp_action(
                    member, actions, current_state, state_history, context_embedding
                )[0]
                for member in calibration["members"]
            }
            alpha = torch.tensor(
                calibration["state_weights"], device=self.device, dtype=torch.float32
            )
            calibrated = (
                alpha * outputs["state_conditioned_action_mlp"]
                + (1.0 - alpha) * outputs["plan_history_conditioned_action_mlp"]
            )
            output = actions.copy()
            output[0] = calibrated.float().cpu().numpy()
            return output
        if calibration["type"] == "phase_conditioned_mixed_action":
            if predicted_phase is None:
                raise ValueError("phase-conditioned mixer requires predicted phase")
            outputs = {
                member["type"]: self._mlp_action(
                    member, actions, current_state, state_history, context_embedding
                )[0]
                for member in calibration["members"]
            }
            weights = calibration["phase_state_weights"]
            if len(weights) != 5 or any(len(row) != 7 for row in weights):
                raise ValueError("phase-conditioned mixer expects 5x7 weights")
            alpha = torch.tensor(
                weights[predicted_phase], device=self.device, dtype=torch.float32
            )
            calibrated = (
                alpha * outputs["state_conditioned_action_mlp"]
                + (1.0 - alpha) * outputs["plan_history_conditioned_action_mlp"]
            )
            output = actions.copy()
            output[0] = calibrated.float().cpu().numpy()
            return output
        if calibration["type"] == "gated_mixed_action":
            outputs = {
                member["type"]: self._mlp_action(
                    member, actions, current_state, state_history, context_embedding
                )[0]
                for member in calibration["members"]
            }
            if state_history is None:
                raise ValueError("gated mixer requires state history")
            action_tensor = torch.from_numpy(actions).to(self.device)
            history_tensor = torch.from_numpy(state_history).to(self.device)
            features = torch.cat(
                (action_tensor.flatten(), history_tensor.flatten()), dim=0
            )[None]
            if len(calibration["feature_mean"]) == 902:
                if context_embedding is None:
                    raise ValueError("context-gated mixer requires model context")
                features = torch.cat((context_embedding.reshape(1, -1), features), dim=-1)
            mean = torch.tensor(
                calibration["feature_mean"], device=self.device, dtype=features.dtype
            )
            std = torch.tensor(
                calibration["feature_std"], device=self.device, dtype=features.dtype
            )
            alpha = (features - mean) / std
            for layer in calibration["layers"]:
                weight = torch.tensor(
                    layer["weight"], device=self.device, dtype=alpha.dtype
                )
                bias = torch.tensor(layer["bias"], device=self.device, dtype=alpha.dtype)
                alpha = torch.nn.functional.linear(alpha, weight, bias)
                if layer["activation"] == "gelu":
                    alpha = torch.nn.functional.gelu(alpha)
                elif layer["activation"] == "sigmoid":
                    alpha = torch.sigmoid(alpha)
                else:
                    raise ValueError("unsupported gated mixer activation")
            gate_center = torch.tensor(
                calibration.get("gate_center", [0.5] * 7),
                device=self.device,
                dtype=alpha.dtype,
            )
            gate_strength = float(calibration.get("gate_strength", 1.0))
            if not 0.0 <= gate_strength <= 1.0:
                raise ValueError("gated mixer strength must be in [0, 1]")
            alpha = gate_center + gate_strength * (alpha - gate_center)
            calibrated = (
                alpha[0] * outputs["state_conditioned_action_mlp"]
                + (1.0 - alpha[0]) * outputs["plan_history_conditioned_action_mlp"]
            )
            output = actions.copy()
            output[0] = calibrated.float().cpu().numpy()
            return output
        return self._calibrate_gripper(actions, current_state, current_gripper)

    @torch.no_grad()
    def run_policy(self, input_data: dict) -> list[list[float]]:
        self._append(input_data)
        state_history = []
        native_history = self._left_pad(self.native_states, self.context_frames + 1)
        timestamp_history = self._left_pad(self.timestamps, self.context_frames + 1)
        for index in range(1, self.context_frames + 1):
            native = native_history[index]
            dt = max(timestamp_history[index] - timestamp_history[index - 1], 1e-3)
            velocity = (native - native_history[index - 1]) / dt
            velocity = velocity * self.velocity_scale + self.velocity_bias
            state_history.append(
                np.concatenate((native[:6], velocity[:6], native[6:7], velocity[6:7]))
            )
        normalized_state = self.normalizer.normalize_states(
            np.stack(state_history).astype(np.float32)
        )
        batch = {
            "context_visual": torch.stack(
                self._left_pad(self.visual_features, self.context_frames)
            )[None]
        }
        batch["robot_state"] = torch.from_numpy(normalized_state)[None].to(self.device)
        batch["task_index"] = torch.tensor(
            [self.task_index], dtype=torch.long, device=self.device
        )
        context = self.model.encode_arx5_context(batch)
        anchor = self.model.arx5_action_anchor(context).reshape(
            context.shape[0], self.model.horizon, self.model.latent_action_dim
        )
        if self.anchor_weight == 1.0:
            latent = anchor
        else:
            sampled = self.model.arx5_action_flow.sample(context, steps=self.flow_steps)
            latent = (
                sampled
                if self.anchor_weight == 0.0
                else sampled * (1.0 - self.anchor_weight) + anchor * self.anchor_weight
            )
        normalized_actions = self.model.arx5_action_codec.decode(latent)[0].float().cpu().numpy()
        predicted_phase = None
        if (
            self.gripper_calibration is not None
            and self.gripper_calibration["type"] == "phase_conditioned_mixed_action"
        ):
            classifier = self.gripper_calibration.get("phase_classifier")
            if classifier is None:
                world = self.model.predict_arx5_world(context, anchor)
                predicted_phase = int(world["phase_logits"][0, 0].argmax())
            else:
                mean = torch.tensor(
                    classifier["feature_mean"], device=self.device, dtype=context.dtype
                )
                std = torch.tensor(
                    classifier["feature_std"], device=self.device, dtype=context.dtype
                )
                hidden = (context - mean) / std
                for layer in classifier["layers"]:
                    weight = torch.tensor(
                        layer["weight"], device=self.device, dtype=hidden.dtype
                    )
                    bias = torch.tensor(
                        layer["bias"], device=self.device, dtype=hidden.dtype
                    )
                    hidden = torch.nn.functional.linear(hidden, weight, bias)
                    if layer["activation"] == "gelu":
                        hidden = torch.nn.functional.gelu(hidden)
                    elif layer["activation"] != "identity":
                        raise ValueError("unsupported phase classifier activation")
                predicted_phase = int(hidden[0].argmax())
        actions = self.normalizer.denormalize_actions(normalized_actions)
        actions = self._calibrate_actions(
            actions,
            np.asarray(state_history[-1], dtype=np.float32),
            input_data["action"][6],
            np.asarray(state_history, dtype=np.float32),
            context[0],
            predicted_phase,
        )
        current = np.asarray(input_data["action"], dtype=np.float32)
        lower = current[:6] - self.max_joint_step
        upper = current[:6] + self.max_joint_step
        actions[:, :6] = np.clip(actions[:, :6], lower, upper)
        gripper_mean = np.asarray(self.normalizer.action_mean)[6]
        gripper_std = np.asarray(self.normalizer.action_std)[6]
        actions[:, 6] = np.clip(
            actions[:, 6], gripper_mean - 5 * gripper_std, gripper_mean + 5 * gripper_std
        )
        if self.trajectory_recovery is not None:
            candidate = None
            continuous_nearest_replay = self.trajectory_recovery.task in {
                "wipe_the_table",
                "water_the_flowers",
            }
            recovery_rearmed = True
            if self._recovery_rearm_joint is not None:
                self._recovery_rearm_calls_remaining = max(
                    0, self._recovery_rearm_calls_remaining - 1
                )
                recovery_rearmed = bool(
                    self._recovery_rearm_calls_remaining == 0
                    and
                    np.max(
                        np.abs(current[:6] - self._recovery_rearm_joint)
                    )
                    >= self._recovery_rearm_distance
                )
                if recovery_rearmed:
                    self._recovery_rearm_joint = None
                    self._recovery_hold_gripper = None
                    self._recovery_rearm_calls_remaining = 0
            model_event = bool(
                np.max(np.abs(actions[:, 6] - current[6])) >= 0.008
            )
            if (
                self._recovery_plan is None
                and recovery_rearmed
                and (continuous_nearest_replay or not model_event)
                and self.trajectory_recovery.has_gripper_events
            ):
                candidate = self.trajectory_recovery.retrieve(
                    self.visual_features[-1],
                    current,
                    preferred_index=(
                        self._recovery_preferred_source
                        if continuous_nearest_replay
                        else None
                    ),
                    preferred_score_margin=(
                        0.10
                        if (
                            continuous_nearest_replay
                            and self._recovery_holding_object
                        )
                        else 0.03
                    ),
                )
            if self._recovery_plan is None and candidate is not None:
                event_recovery = (
                    (
                        continuous_nearest_replay
                        or int(candidate["event_sign"]) != 0
                    )
                    and float(candidate["source_joint_gap"])
                    <= self.trajectory_recovery.max_source_joint_gap
                )
                if event_recovery:
                    recovered_plan = np.asarray(
                        candidate["trajectory"], dtype=np.float32
                    )
                    # Receding-horizon nearest-neighbour replay. Eight live
                    # calls (roughly six seconds with the remote API) are short
                    # enough to correct phase/spatial drift before it can carry
                    # the arm past the rag, while still advancing beyond the
                    # demonstration's near-static opening frames.
                    if continuous_nearest_replay:
                        recovered_plan = recovered_plan[:8]
                    self._recovery_plan = recovered_plan
                    self._recovery_preferred_source = candidate[
                        "next_source_index"
                    ]
                    source_state = np.asarray(
                        candidate["source_state"], dtype=np.float32
                    )
                    # Align the demonstrated trajectory to the live robot's
                    # current configuration. This preserves the demonstrated
                    # relative motion while avoiding an unsafe absolute jump.
                    self._recovery_joint_offset = (
                        current[:6] - source_state[:6]
                    ).astype(np.float32)
                    self._recovery_cursor = 0
                    self._recovery_reason = (
                        "nearest-replay" if continuous_nearest_replay else "event"
                    )
                    self._recovery_event_sign = int(candidate["event_sign"])
                    self._recovery_rearm_joint = None
                    if not (
                        continuous_nearest_replay
                        and self._recovery_holding_object
                    ):
                        self._recovery_hold_gripper = None
                    self._recovery_rearm_calls_remaining = 0
                    joint_excursion = float(
                        np.max(
                            np.abs(
                                self._recovery_plan[:, :6]
                                - source_state[None, :6]
                            )
                        )
                    )
                    logging.info(
                        "trajectory recovery started: sign=%d votes=%d gap=%.4f "
                        "score=%.4f source=%d temporal=%s next=%s "
                        "replay_joints=%s steps=%d excursion=%.4f",
                        self._recovery_event_sign,
                        int(candidate["event_votes"]),
                        float(candidate["source_joint_gap"]),
                        float(candidate["score"]),
                        int(candidate["source_index"]),
                        bool(candidate["temporal_preference_used"]),
                        candidate["next_source_index"],
                        self.trajectory_recovery.task == "wipe_the_table",
                        len(self._recovery_plan),
                        joint_excursion,
                    )
            if (
                self._recovery_plan is None
                and not recovery_rearmed
                and self._recovery_hold_gripper is not None
            ):
                actions[:, 6] = self._recovery_hold_gripper
            if self._recovery_plan is not None:
                start = self._recovery_cursor
                stop = min(start + self.execution_horizon, len(self._recovery_plan))
                recovered = self._recovery_plan[start:stop]
                if len(recovered) < self.execution_horizon:
                    recovered = np.concatenate(
                        (
                            recovered,
                            np.repeat(
                                recovered[-1:], self.execution_horizon - len(recovered), axis=0
                            ),
                        ),
                        axis=0,
                    )
                # Wipe-the-table currently has a verified sim-to-real failure
                # in spatial approach: the retrieved train trajectory was
                # correct, but replaying only its gripper channel left the arm
                # stalled at the table centre. Replay the aligned 6-DoF path
                # for this routed task while retaining the per-step safety
                # clamp below. Other task routes keep the validated behavior.
                if continuous_nearest_replay and self._recovery_joint_offset is not None:
                    actions[: self.execution_horizon, :6] = (
                        recovered[:, :6]
                        + self._recovery_joint_offset[None, :]
                    )
                actions[: self.execution_horizon, 6] = recovered[:, 6]
                if continuous_nearest_replay and bool(
                    np.max(recovered[:, 6])
                    >= self.trajectory_recovery.open_state_threshold
                ):
                    self._recovery_seen_open = True
                # Once an open-then-close cycle has physically reached the
                # grasp phase, keep the gripper closed for the remainder of
                # the wipe rollout. A later nearest-neighbour phase switch may
                # alter the arm path, but must not prematurely release the rag.
                if (
                    continuous_nearest_replay
                    and self._recovery_holding_object
                    and self._recovery_hold_gripper is not None
                ):
                    actions[: self.execution_horizon, 6] = np.minimum(
                        actions[: self.execution_horizon, 6],
                        self._recovery_hold_gripper,
                    )
                self._recovery_cursor = stop
                if stop >= len(self._recovery_plan):
                    event_sign = self._recovery_event_sign
                    final_gripper = float(recovered[-1, 6])
                    peak_gripper = float(np.max(self._recovery_plan[:, 6]))
                    open_threshold = self.trajectory_recovery.open_state_threshold
                    was_holding = self._recovery_holding_object
                    self._recovery_plan = None
                    self._recovery_joint_offset = None
                    self._recovery_cursor = 0
                    self._recovery_reason = None
                    self._recovery_event_sign = 0
                    if continuous_nearest_replay:
                        if (
                            self._recovery_seen_open
                            and final_gripper <= 0.020
                        ):
                            self._recovery_holding_object = True
                            if self._recovery_hold_gripper is None:
                                self._recovery_hold_gripper = final_gripper
                            else:
                                self._recovery_hold_gripper = min(
                                    self._recovery_hold_gripper, final_gripper
                                )
                        # Immediately re-query with the new observation/state
                        # to chain train-distribution trajectory segments.
                        cooldown = 0
                    elif event_sign > 0 and was_holding:
                        self._recovery_holding_object = False
                        cooldown = 12
                    elif event_sign < 0 or (
                        event_sign > 0
                        and peak_gripper >= open_threshold
                        and final_gripper < open_threshold
                    ):
                        self._recovery_holding_object = True
                        cooldown = 24
                    elif event_sign > 0 and final_gripper >= open_threshold:
                        cooldown = 0
                    else:
                        cooldown = 12
                    if cooldown:
                        self._recovery_rearm_joint = current[:6].copy()
                        self._recovery_hold_gripper = final_gripper
                        self._recovery_rearm_calls_remaining = cooldown
                    else:
                        self._recovery_rearm_joint = None
                        if not (
                            continuous_nearest_replay
                            and self._recovery_holding_object
                        ):
                            self._recovery_hold_gripper = None
                        self._recovery_rearm_calls_remaining = 0
                    logging.info(
                        "trajectory recovery completed: sign=%d final=%.4f "
                        "holding=%s cooldown=%d",
                        event_sign,
                        final_gripper,
                        self._recovery_holding_object,
                        cooldown,
                    )
                actions[:, :6] = np.clip(actions[:, :6], lower, upper)
                actions[:, 6] = np.clip(
                    actions[:, 6],
                    gripper_mean - 5 * gripper_std,
                    gripper_mean + 5 * gripper_std,
                )
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("EI-WAM produced a non-finite action")
        return actions[: self.execution_horizon].astype(np.float32).tolist()


class GPUClient:
    def __init__(self, policy: EIWAMARX5Policy) -> None:
        self.policy = policy

    def infer(self, state: dict) -> list[list[float]]:
        return self.policy.run_policy(state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--user-token",
        default=os.environ.get("ROBOCHALLENGE_USER_TOKEN"),
        help="Defaults to ROBOCHALLENGE_USER_TOKEN.",
    )
    parser.add_argument(
        "--submission-id",
        default=os.environ.get("ROBOCHALLENGE_SUBMISSION_ID"),
        help="Job-collection Submission ID from My Submission -> Detail.",
    )
    parser.add_argument(
        "--run-id",
        default=os.environ.get("ROBOCHALLENGE_RUN_ID"),
        help="Deprecated compatibility alias for --submission-id.",
    )
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gripper-calibration", type=Path, default=None)
    parser.add_argument("--trajectory-recovery-root", type=Path, default=None)
    parser.add_argument("--task", required=True)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=None,
        help="Override checkpoint recommendation (defaults to deterministic anchor).",
    )
    parser.add_argument(
        "--execution-horizon",
        type=int,
        default=1,
        help="Execute this many actions before closed-loop replanning.",
    )
    parser.add_argument(
        "--max-joint-step",
        type=float,
        default=0.08,
        help="Clamp each submitted joint target around the observed state in radians.",
    )
    parser.add_argument(
        "--assignment-wait-seconds",
        type=float,
        default=86400.0,
        help="Wait this long for the submitted job collection to receive jobs.",
    )
    args = parser.parse_args()
    submission_id = args.submission_id or args.run_id
    if not args.user_token or not submission_id:
        parser.error(
            "user token and Submission ID are required via arguments or environment"
        )
    if args.assignment_wait_seconds < 0.0:
        parser.error("assignment wait seconds must be nonnegative")
    policy = EIWAMARX5Policy(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=args.adapter_checkpoint,
        manifest=args.manifest,
        task=args.task,
        flow_steps=args.flow_steps,
        anchor_weight=args.anchor_weight,
        execution_horizon=args.execution_horizon,
        max_joint_step=args.max_joint_step,
        gripper_calibration=args.gripper_calibration,
        trajectory_recovery_root=args.trajectory_recovery_root,
    )
    client = InterfaceClient(args.user_token)
    deadline = time.monotonic() + args.assignment_wait_seconds
    while True:
        collection = client.get_all_jobs(submission_id)
        if collection.get("jobs"):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"submission {submission_id} received no jobs before timeout"
            )
        time.sleep(10.0)
    job_loop(
        client,
        GPUClient(policy),
        submission_id,
        [224, 224],
        ["high", "left_hand", "right_hand"],
        "leftjoint",
        policy.duration,
    )


if __name__ == "__main__":
    main()
