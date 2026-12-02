#!/usr/bin/env python3
"""Stratified offline evaluation and flow/anchor selection for EI-WAM."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sparseroute_wam.data import RoboChallengeARX5Dataset
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch, move_batch


def empty_stat() -> dict[str, float]:
    return defaultdict(float)


def add_errors(
    stat: dict[str, float],
    normalized_error: torch.Tensor,
    native_error: torch.Tensor,
) -> None:
    stat["samples"] += float(normalized_error.shape[0])
    stat["normalized_action_sum"] += float(normalized_error.sum())
    stat["normalized_action_count"] += float(normalized_error.numel())
    stat["normalized_joint_sum"] += float(normalized_error[..., :6].sum())
    stat["normalized_joint_count"] += float(normalized_error[..., :6].numel())
    stat["normalized_gripper_sum"] += float(normalized_error[..., 6].sum())
    stat["normalized_gripper_count"] += float(normalized_error[..., 6].numel())
    stat["first_joint_sum"] += float(normalized_error[:, 0, :6].sum())
    stat["first_joint_count"] += float(normalized_error[:, 0, :6].numel())
    stat["native_joint_sum"] += float(native_error[..., :6].sum())
    stat["native_joint_count"] += float(native_error[..., :6].numel())
    stat["native_gripper_sum"] += float(native_error[..., 6].sum())
    stat["native_gripper_count"] += float(native_error[..., 6].numel())


def finalize(stat: dict[str, float]) -> dict[str, float | int]:
    return {
        "samples": int(stat["samples"]),
        "normalized_action_mae": stat["normalized_action_sum"]
        / stat["normalized_action_count"],
        "normalized_joint_mae": stat["normalized_joint_sum"]
        / stat["normalized_joint_count"],
        "normalized_gripper_mae": stat["normalized_gripper_sum"]
        / stat["normalized_gripper_count"],
        "normalized_first_joint_mae": stat["first_joint_sum"]
        / stat["first_joint_count"],
        "native_joint_mae": stat["native_joint_sum"] / stat["native_joint_count"],
        "native_gripper_mae": stat["native_gripper_sum"]
        / stat["native_gripper_count"],
    }


def make_record(
    joint_thresholds: list[float], gripper_thresholds: list[float]
) -> dict[str, object]:
    def thresholds() -> dict[tuple[float, float], dict[str, object]]:
        return {
            (joint, gripper): {
                "windows": 0,
                "first_pass": 0,
                "chunk_pass": 0,
                "episodes": defaultdict(lambda: [0, 0]),
            }
            for joint in joint_thresholds
            for gripper in gripper_thresholds
        }

    return {
        "overall": empty_stat(),
        "by_robot": defaultdict(empty_stat),
        "by_task": defaultdict(empty_stat),
        "by_phase": defaultdict(empty_stat),
        "by_robot_phase": defaultdict(empty_stat),
        "joint_errors": [],
        "thresholds": thresholds(),
        "thresholds_by_robot": defaultdict(thresholds),
        "thresholds_by_task": defaultdict(thresholds),
        "thresholds_by_phase": defaultdict(thresholds),
        "thresholds_by_robot_phase": defaultdict(thresholds),
    }


def accumulate_thresholds(
    thresholds: dict[tuple[float, float], dict[str, object]],
    native_error: torch.Tensor,
    episode_names: list[str] | tuple[str, ...],
) -> None:
    for (joint_threshold, gripper_threshold), threshold_stat in thresholds.items():
        first_pass = (
            native_error[:, 0, :6].amax(dim=-1) <= joint_threshold
        ) & (native_error[:, 0, 6] <= gripper_threshold)
        chunk_pass = (
            native_error[..., :6].amax(dim=(1, 2)) <= joint_threshold
        ) & (native_error[..., 6].amax(dim=1) <= gripper_threshold)
        threshold_stat["windows"] += int(native_error.shape[0])
        threshold_stat["first_pass"] += int(first_pass.sum())
        threshold_stat["chunk_pass"] += int(chunk_pass.sum())
        for sample_index, episode_name in enumerate(episode_names):
            episode_stat = threshold_stat["episodes"][episode_name]
            episode_stat[0] += int(first_pass[sample_index])
            episode_stat[1] += 1


def accumulate_record(
    record: dict[str, object],
    *,
    normalized_error: torch.Tensor,
    native_error: torch.Tensor,
    episode_names: list[str] | tuple[str, ...],
    robot_ids: list[str] | tuple[str, ...],
    tasks: list[str] | tuple[str, ...],
    phases: list[int] | tuple[int, ...] | None = None,
) -> None:
    add_errors(record["overall"], normalized_error, native_error)
    record["joint_errors"].append(normalized_error[..., :6].cpu())
    accumulate_thresholds(record["thresholds"], native_error, episode_names)
    task_indices: dict[str, list[int]] = defaultdict(list)
    robot_indices: dict[str, list[int]] = defaultdict(list)
    for sample_index, robot_id in enumerate(robot_ids):
        robot_indices[robot_id].append(sample_index)
    for robot_id, indices in robot_indices.items():
        accumulate_thresholds(
            record["thresholds_by_robot"][robot_id],
            native_error[indices],
            [episode_names[index] for index in indices],
        )
    for sample_index, task in enumerate(tasks):
        task_indices[task].append(sample_index)
    for task, indices in task_indices.items():
        accumulate_thresholds(
            record["thresholds_by_task"][task],
            native_error[indices],
            [episode_names[index] for index in indices],
        )
    if phases is not None:
        phase_indices: dict[int, list[int]] = defaultdict(list)
        robot_phase_indices: dict[tuple[str, int], list[int]] = defaultdict(list)
        for sample_index, phase in enumerate(phases):
            phase_indices[int(phase)].append(sample_index)
            robot_phase_indices[(robot_ids[sample_index], int(phase))].append(sample_index)
        for phase, indices in phase_indices.items():
            accumulate_thresholds(
                record["thresholds_by_phase"][phase],
                native_error[indices],
                [episode_names[index] for index in indices],
            )
        for robot_phase, indices in robot_phase_indices.items():
            accumulate_thresholds(
                record["thresholds_by_robot_phase"][robot_phase],
                native_error[indices],
                [episode_names[index] for index in indices],
            )
    for sample_index, (robot_id, task) in enumerate(zip(robot_ids, tasks)):
        sample_normalized = normalized_error[sample_index : sample_index + 1]
        sample_native = native_error[sample_index : sample_index + 1]
        add_errors(record["by_robot"][robot_id], sample_normalized, sample_native)
        add_errors(record["by_task"][task], sample_normalized, sample_native)
        if phases is not None:
            robot_phase = (robot_id, int(phases[sample_index]))
            add_errors(
                record["by_phase"][int(phases[sample_index])],
                sample_normalized,
                sample_native,
            )
            add_errors(
                record["by_robot_phase"][robot_phase],
                sample_normalized,
                sample_native,
            )


def render_thresholds(
    thresholds: dict[tuple[float, float], dict[str, object]]
) -> dict[str, object]:
    replay_proxy = {}
    for (joint_threshold, gripper_threshold), threshold_stat in sorted(thresholds.items()):
        episode_rates = [
            passed / total for passed, total in threshold_stat["episodes"].values()
        ]
        key = f"joint_{joint_threshold:g}_gripper_{gripper_threshold:g}"
        replay_proxy[key] = {
            "joint_threshold_radians": joint_threshold,
            "gripper_threshold_metres": gripper_threshold,
            "windows": threshold_stat["windows"],
            "episodes": len(episode_rates),
            "first_step_window_pass_rate": threshold_stat["first_pass"]
            / threshold_stat["windows"],
            "full_chunk_window_pass_rate": threshold_stat["chunk_pass"]
            / threshold_stat["windows"],
            "episode_95pct_first_step_pass_rate": sum(
                rate >= 0.95 for rate in episode_rates
            )
            / len(episode_rates),
            "mean_episode_first_step_pass_rate": float(np.mean(episode_rates)),
        }
    return replay_proxy


def render_record(record: dict[str, object]) -> dict[str, object]:
    joint_errors = torch.cat(record["joint_errors"])
    return {
        "overall": {
            **finalize(record["overall"]),
            "normalized_joint_p95": float(torch.quantile(joint_errors, 0.95)),
        },
        "by_robot": {
            name: finalize(stat) for name, stat in sorted(record["by_robot"].items())
        },
        "by_task": {
            name: finalize(stat) for name, stat in sorted(record["by_task"].items())
        },
        "by_phase": {
            str(phase): finalize(stat)
            for phase, stat in sorted(record["by_phase"].items())
        },
        "by_robot_phase": {
            f"{robot_id}|phase_{phase}": finalize(stat)
            for (robot_id, phase), stat in sorted(record["by_robot_phase"].items())
        },
        "offline_replay_proxy": render_thresholds(record["thresholds"]),
        "offline_replay_proxy_by_robot": {
            robot_id: render_thresholds(thresholds)
            for robot_id, thresholds in sorted(record["thresholds_by_robot"].items())
        },
        "offline_replay_proxy_by_task": {
            task: render_thresholds(thresholds)
            for task, thresholds in sorted(record["thresholds_by_task"].items())
        },
        "offline_replay_proxy_by_phase": {
            str(phase): render_thresholds(thresholds)
            for phase, thresholds in sorted(record["thresholds_by_phase"].items())
        },
        "offline_replay_proxy_by_robot_phase": {
            f"{robot_id}|phase_{phase}": render_thresholds(thresholds)
            for (robot_id, phase), thresholds in sorted(
                record["thresholds_by_robot_phase"].items()
            )
        },
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--anchor-weights", nargs="+", type=float, default=[0.5])
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument(
        "--gripper-calibration",
        type=Path,
        default=None,
        help=(
            "Optional train-only affine calibration JSON. Applies "
            "native_gripper = scale * prediction + bias before scoring."
        ),
    )
    parser.add_argument(
        "--state-mode",
        choices=("recorded", "online-derived", "calibrated-derived"),
        default="recorded",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Compute only the primary action-error/pass metrics for fast candidate screening.",
    )
    parser.add_argument(
        "--deployment-only",
        action="store_true",
        help="Compute primary metrics plus the deployment clamp sweep, omitting baselines and motion-conditioned metrics.",
    )
    parser.add_argument(
        "--joint-thresholds",
        nargs="+",
        type=float,
        default=[0.03, 0.05, 0.08, 0.10],
        help="Native-radian thresholds for offline replay pass curves.",
    )
    parser.add_argument(
        "--gripper-thresholds",
        nargs="+",
        type=float,
        default=[0.0005, 0.001, 0.002],
        help="Native-metre thresholds for offline replay pass curves.",
    )
    parser.add_argument(
        "--motion-joint-threshold",
        type=float,
        default=0.03,
        help="A window is dynamic when its demonstrated chunk moves any joint beyond this many radians.",
    )
    parser.add_argument(
        "--motion-gripper-threshold",
        type=float,
        default=0.0005,
        help="A window is dynamic when its demonstrated chunk moves the gripper beyond this many metres.",
    )
    parser.add_argument(
        "--max-joint-step-sweep",
        nargs="+",
        type=float,
        default=[0.03, 0.05, 0.08, 0.10, 0.15],
        help="Deployment-equivalent first-step joint clamps to evaluate in radians.",
    )
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        raise ValueError("cpu threads must be positive")
    if args.primary_only and args.deployment_only:
        raise ValueError("primary-only and deployment-only are mutually exclusive")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    if any(not 0.0 <= weight <= 1.0 for weight in args.anchor_weights):
        raise ValueError("anchor weights must be in [0, 1]")
    if any(value <= 0.0 for value in (*args.joint_thresholds, *args.gripper_thresholds)):
        raise ValueError("offline replay thresholds must be positive")
    if args.motion_joint_threshold <= 0.0 or args.motion_gripper_threshold <= 0.0:
        raise ValueError("motion thresholds must be positive")
    if any(value <= 0.0 for value in args.max_joint_step_sweep):
        raise ValueError("max joint step sweep must be positive")

    manifest_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    gripper_calibration = None
    if args.gripper_calibration is not None:
        calibration_payload = json.loads(
            args.gripper_calibration.read_text(encoding="utf-8")
        )
        selected = calibration_payload["selected"]
        gripper_calibration = {
            "source": str(args.gripper_calibration.resolve()),
            "fit_split": calibration_payload["fit_split"],
            "type": selected.get("type", "affine"),
            "selection": selected["name"],
        }
        if gripper_calibration["type"] == "affine":
            gripper_calibration["scale"] = float(selected["scale"])
            gripper_calibration["bias"] = float(selected["bias"])
        elif gripper_calibration["type"] == "state_conditioned_affine":
            gripper_calibration["feature_names"] = list(selected["feature_names"])
            gripper_calibration["coefficients"] = [
                float(value) for value in selected["coefficients"]
            ]
            valid_features = {
                ("prediction", "current_gripper", "bias"),
                (
                    "prediction",
                    "current_gripper",
                    "current_gripper_velocity",
                    "bias",
                ),
            }
            if tuple(gripper_calibration["feature_names"]) not in valid_features:
                raise ValueError("unsupported state-conditioned gripper features")
        elif gripper_calibration["type"] == "state_conditioned_mlp":
            gripper_calibration.update(
                {
                    "base": selected["base"],
                    "feature_mean": [float(value) for value in selected["feature_mean"]],
                    "feature_std": [float(value) for value in selected["feature_std"]],
                    "minimum": float(selected["minimum"]),
                    "maximum": float(selected["maximum"]),
                    "layers": selected["layers"],
                }
            )
            if len(gripper_calibration["feature_mean"]) != 21:
                raise ValueError("state-conditioned MLP expects 21 input features")
            if gripper_calibration["base"] not in {"current_gripper", "model_prediction"}:
                raise ValueError("unsupported state-conditioned MLP base")
        elif gripper_calibration["type"] == "state_conditioned_mlp_ensemble":
            gripper_calibration["weights"] = [
                float(value) for value in selected["weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            if len(gripper_calibration["weights"]) != len(gripper_calibration["members"]):
                raise ValueError("MLP ensemble weights/members length mismatch")
            if not gripper_calibration["members"] or sum(gripper_calibration["weights"]) <= 0:
                raise ValueError("MLP ensemble must contain positive total weight")
            if any(
                member.get("type") != "state_conditioned_mlp"
                for member in gripper_calibration["members"]
            ):
                raise ValueError("MLP ensemble contains an unsupported member")
        elif gripper_calibration["type"] == "phase_conditioned_gripper_mlp_ensemble":
            gripper_calibration["phase_weights"] = [
                [float(value) for value in row] for row in selected["phase_weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            gripper_calibration["phase_classifier"] = selected.get("phase_classifier")
            if len(gripper_calibration["phase_weights"]) != 5:
                raise ValueError("phase-conditioned gripper ensemble expects five phases")
            member_count = len(gripper_calibration["members"])
            if member_count == 0 or any(
                len(row) != member_count or sum(row) <= 0
                for row in gripper_calibration["phase_weights"]
            ):
                raise ValueError("invalid phase-conditioned gripper weights")
            if any(
                member.get("type") != "state_conditioned_mlp"
                for member in gripper_calibration["members"]
            ):
                raise ValueError("phase-conditioned gripper ensemble contains unsupported member")
        elif gripper_calibration["type"] == "state_conditioned_action_mlp":
            gripper_calibration.update(
                {
                    "base": selected["base"],
                    "feature_mean": [float(value) for value in selected["feature_mean"]],
                    "feature_std": [float(value) for value in selected["feature_std"]],
                    "output_scale": [float(value) for value in selected["output_scale"]],
                    "minimum": [float(value) for value in selected["minimum"]],
                    "maximum": [float(value) for value in selected["maximum"]],
                    "layers": selected["layers"],
                }
            )
            if len(gripper_calibration["feature_mean"]) != 21:
                raise ValueError("state-conditioned action MLP expects 21 input features")
            if any(
                len(gripper_calibration[key]) != 7
                for key in ("output_scale", "minimum", "maximum")
            ):
                raise ValueError("state-conditioned action MLP expects seven outputs")
            if gripper_calibration["base"] != "model_prediction":
                raise ValueError("unsupported state-conditioned action MLP base")
        elif gripper_calibration["type"] == "state_conditioned_action_mlp_ensemble":
            gripper_calibration["weights"] = [
                float(value) for value in selected["weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            if len(gripper_calibration["weights"]) != len(gripper_calibration["members"]):
                raise ValueError("action MLP ensemble weights/members length mismatch")
            if not gripper_calibration["members"] or sum(gripper_calibration["weights"]) <= 0:
                raise ValueError("action MLP ensemble must contain positive total weight")
            if any(
                member.get("type") != "state_conditioned_action_mlp"
                for member in gripper_calibration["members"]
            ):
                raise ValueError("action MLP ensemble contains an unsupported member")
        elif gripper_calibration["type"] == "plan_history_conditioned_action_mlp":
            gripper_calibration.update(
                {
                    "base": selected["base"],
                    "feature_mean": [float(value) for value in selected["feature_mean"]],
                    "feature_std": [float(value) for value in selected["feature_std"]],
                    "output_scale": [float(value) for value in selected["output_scale"]],
                    "minimum": [float(value) for value in selected["minimum"]],
                    "maximum": [float(value) for value in selected["maximum"]],
                    "layers": selected["layers"],
                }
            )
            if len(gripper_calibration["feature_mean"]) not in {126, 902}:
                raise ValueError("plan/history action MLP expects 126 or 902 input features")
            if any(
                len(gripper_calibration[key]) != 7
                for key in ("output_scale", "minimum", "maximum")
            ):
                raise ValueError("plan/history action MLP expects seven outputs")
        elif gripper_calibration["type"] == "plan_history_conditioned_action_mlp_ensemble":
            gripper_calibration["weights"] = [
                float(value) for value in selected["weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            if len(gripper_calibration["weights"]) != len(gripper_calibration["members"]):
                raise ValueError("plan/history ensemble weights/members length mismatch")
            if not gripper_calibration["members"] or sum(gripper_calibration["weights"]) <= 0:
                raise ValueError("plan/history ensemble must contain positive total weight")
            if any(
                member.get("type") != "plan_history_conditioned_action_mlp"
                for member in gripper_calibration["members"]
            ):
                raise ValueError("plan/history ensemble contains an unsupported member")
        elif gripper_calibration["type"] == "mixed_action_mlp_ensemble":
            gripper_calibration["weights"] = [
                float(value) for value in selected["weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            if len(gripper_calibration["weights"]) != len(gripper_calibration["members"]):
                raise ValueError("mixed action ensemble weights/members length mismatch")
            if not gripper_calibration["members"] or sum(gripper_calibration["weights"]) <= 0:
                raise ValueError("mixed action ensemble must contain positive total weight")
            valid_member_types = {
                "state_conditioned_action_mlp",
                "plan_history_conditioned_action_mlp",
            }
            if any(
                member.get("type") not in valid_member_types
                for member in gripper_calibration["members"]
            ):
                raise ValueError("mixed action ensemble contains an unsupported member")
        elif gripper_calibration["type"] == "per_dimension_mixed_action":
            gripper_calibration["state_weights"] = [
                float(value) for value in selected["state_weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            if len(gripper_calibration["state_weights"]) != 7:
                raise ValueError("per-dimension mixer expects seven weights")
            if len(gripper_calibration["members"]) != 2:
                raise ValueError("per-dimension mixer expects two members")
            expected_types = {
                "state_conditioned_action_mlp",
                "plan_history_conditioned_action_mlp",
            }
            if {member.get("type") for member in gripper_calibration["members"]} != expected_types:
                raise ValueError("per-dimension mixer requires state and plan/history members")
        elif gripper_calibration["type"] == "phase_conditioned_mixed_action":
            gripper_calibration["phase_state_weights"] = [
                [float(value) for value in row]
                for row in selected["phase_state_weights"]
            ]
            gripper_calibration["members"] = selected["members"]
            gripper_calibration["phase_classifier"] = selected.get("phase_classifier")
            if len(gripper_calibration["phase_state_weights"]) != 5 or any(
                len(row) != 7 for row in gripper_calibration["phase_state_weights"]
            ):
                raise ValueError("phase-conditioned mixer expects 5x7 weights")
            expected_types = {
                "state_conditioned_action_mlp",
                "plan_history_conditioned_action_mlp",
            }
            if {member.get("type") for member in gripper_calibration["members"]} != expected_types:
                raise ValueError("phase-conditioned mixer requires state and plan/history members")
            classifier = gripper_calibration["phase_classifier"]
            if classifier is not None and (
                len(classifier.get("feature_mean", [])) != 776
                or len(classifier.get("feature_std", [])) != 776
                or not classifier.get("layers")
            ):
                raise ValueError("learned phase classifier expects 776D context and layers")
        elif gripper_calibration["type"] == "gated_mixed_action":
            gripper_calibration["feature_mean"] = [
                float(value) for value in selected["feature_mean"]
            ]
            gripper_calibration["feature_std"] = [
                float(value) for value in selected["feature_std"]
            ]
            gripper_calibration["layers"] = selected["layers"]
            gripper_calibration["members"] = selected["members"]
            gripper_calibration["gate_strength"] = float(
                selected.get("gate_strength", 1.0)
            )
            gripper_calibration["gate_center"] = [
                float(value) for value in selected.get("gate_center", [0.5] * 7)
            ]
            if len(gripper_calibration["feature_mean"]) not in {126, 902}:
                raise ValueError("gated mixer expects 126 or 902 input features")
            if len(gripper_calibration["gate_center"]) != 7:
                raise ValueError("gated mixer expects seven centre weights")
            if not 0.0 <= gripper_calibration["gate_strength"] <= 1.0:
                raise ValueError("gated mixer strength must be in [0, 1]")
            expected_types = {
                "state_conditioned_action_mlp",
                "plan_history_conditioned_action_mlp",
            }
            if {member.get("type") for member in gripper_calibration["members"]} != expected_types:
                raise ValueError("gated mixer requires state and plan/history members")
        elif gripper_calibration["type"] == "nearest_codebook":
            gripper_calibration["centres"] = [
                float(value) for value in selected["centres"]
            ]
            if not gripper_calibration["centres"]:
                raise ValueError("gripper codebook must not be empty")
        else:
            raise ValueError(
                f"unsupported gripper calibration type {gripper_calibration['type']}"
            )
        if gripper_calibration["fit_split"] != "train":
            raise ValueError("gripper calibration must be fitted on the train split")
        numeric_values = (
            [gripper_calibration["scale"], gripper_calibration["bias"]]
            if gripper_calibration["type"] == "affine"
            else gripper_calibration["coefficients"]
            if gripper_calibration["type"] == "state_conditioned_affine"
            else gripper_calibration["feature_mean"]
            + gripper_calibration["feature_std"]
            + [gripper_calibration["minimum"], gripper_calibration["maximum"]]
            if gripper_calibration["type"] == "state_conditioned_mlp"
            else gripper_calibration["weights"]
            if gripper_calibration["type"] == "state_conditioned_mlp_ensemble"
            else [
                value
                for row in gripper_calibration["phase_weights"]
                for value in row
            ]
            if gripper_calibration["type"] == "phase_conditioned_gripper_mlp_ensemble"
            else gripper_calibration["feature_mean"]
            + gripper_calibration["feature_std"]
            + gripper_calibration["output_scale"]
            + gripper_calibration["minimum"]
            + gripper_calibration["maximum"]
            if gripper_calibration["type"] == "state_conditioned_action_mlp"
            else gripper_calibration["weights"]
            if gripper_calibration["type"] == "state_conditioned_action_mlp_ensemble"
            else gripper_calibration["feature_mean"]
            + gripper_calibration["feature_std"]
            + gripper_calibration["output_scale"]
            + gripper_calibration["minimum"]
            + gripper_calibration["maximum"]
            if gripper_calibration["type"] == "plan_history_conditioned_action_mlp"
            else gripper_calibration["weights"]
            if gripper_calibration["type"] == "plan_history_conditioned_action_mlp_ensemble"
            else gripper_calibration["weights"]
            if gripper_calibration["type"] == "mixed_action_mlp_ensemble"
            else gripper_calibration["state_weights"]
            if gripper_calibration["type"] == "per_dimension_mixed_action"
            else [
                value
                for row in gripper_calibration["phase_state_weights"]
                for value in row
            ]
            + (
                gripper_calibration["phase_classifier"]["feature_mean"]
                + gripper_calibration["phase_classifier"]["feature_std"]
                if gripper_calibration["phase_classifier"] is not None
                else []
            )
            if gripper_calibration["type"] == "phase_conditioned_mixed_action"
            else gripper_calibration["feature_mean"]
            + gripper_calibration["feature_std"]
            + [gripper_calibration["gate_strength"]]
            + gripper_calibration["gate_center"]
            if gripper_calibration["type"] == "gated_mixed_action"
            else gripper_calibration["centres"]
        )
        if not np.isfinite(numeric_values).all():
            raise ValueError("gripper calibration contains non-finite values")
    base_payload = load_torch(args.base_checkpoint)
    adapter_payload = load_torch(args.adapter_checkpoint)
    expected_sha = adapter_payload["base_checkpoint_sha256"]
    actual_sha = EmbodimentIsolatedSparseRouteWAM.file_sha256(args.base_checkpoint)
    if actual_sha != expected_sha:
        raise ValueError("adapter/base checkpoint SHA256 mismatch")
    model = EmbodimentIsolatedSparseRouteWAM(
        build_backbone(base_payload), **adapter_payload["ei_config"]
    )
    model.load_adapter_state_dict(adapter_payload["adapter"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    dataset = RoboChallengeARX5Dataset.from_manifest(
        args.manifest,
        split=args.split,
        tasks=args.tasks,
        feature_cache_root=args.feature_cache_root,
        feature_cache_mmap=True,
        available_cache_only=True,
        state_mode=args.state_mode,
        max_windows=args.max_windows,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    action_mean = torch.tensor(dataset.normalizer.action_mean, device=device)
    action_std = torch.tensor(dataset.normalizer.action_std, device=device)
    state_mean = torch.tensor(dataset.normalizer.state_mean, device=device)
    state_std = torch.tensor(dataset.normalizer.state_std, device=device)
    duration = float(
        manifest_payload["temporal_contract"]["control_duration_seconds"]
    )
    accumulators = {
        weight: make_record(args.joint_thresholds, args.gripper_thresholds)
        for weight in args.anchor_weights
    }
    baseline_accumulators = {
        "hold_current_action": make_record(
            args.joint_thresholds, args.gripper_thresholds
        ),
        "state_velocity_extrapolation": make_record(
            args.joint_thresholds, args.gripper_thresholds
        ),
    }
    motion_accumulators = {
        weight: make_record(args.joint_thresholds, args.gripper_thresholds)
        for weight in args.anchor_weights
    }
    motion_baseline_accumulators = {
        name: make_record(args.joint_thresholds, args.gripper_thresholds)
        for name in baseline_accumulators
    }
    deployment_accumulators = {
        weight: {
            step: make_record(args.joint_thresholds, args.gripper_thresholds)
            for step in args.max_joint_step_sweep
        }
        for weight in args.anchor_weights
    }
    deployment_motion_accumulators = {
        weight: {
            step: make_record(args.joint_thresholds, args.gripper_thresholds)
            for step in args.max_joint_step_sweep
        }
        for weight in args.anchor_weights
    }
    evaluated_windows = 0
    motion_windows = 0

    for batch_index, raw in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        batch = move_batch(raw, device)
        target = batch["future_actions"]
        target_native = batch["future_actions_raw"]
        native_state = batch["robot_state"] * state_std + state_mean
        current_action = torch.cat(
            (native_state[:, -1, :6], native_state[:, -1, 12:13]), dim=-1
        )
        current_velocity = torch.cat(
            (native_state[:, -1, 6:12], native_state[:, -1, 13:14]), dim=-1
        )
        demonstrated_displacement = (target_native - current_action[:, None, :]).abs()
        motion_mask = (
            demonstrated_displacement[..., :6].amax(dim=(1, 2))
            > args.motion_joint_threshold
        ) | (
            demonstrated_displacement[..., 6].amax(dim=1)
            > args.motion_gripper_threshold
        )
        motion_indices = motion_mask.nonzero(as_tuple=False).flatten().tolist()
        motion_episode_names = [raw["episode_name"][i] for i in motion_indices]
        motion_robot_ids = [raw["robot_id"][i] for i in motion_indices]
        motion_tasks = [raw["task_instruction"][i] for i in motion_indices]
        evaluated_windows += int(target.shape[0])
        motion_windows += len(motion_indices)
        context = model.encode_arx5_context(batch)
        anchor = model.arx5_action_anchor(context).reshape(
            context.shape[0], model.horizon, model.latent_action_dim
        )
        sampled = None
        if any(weight < 1.0 for weight in args.anchor_weights):
            with torch.random.fork_rng(
                devices=[device.index or 0] if device.type == "cuda" else []
            ):
                torch.manual_seed(args.seed + batch_index)
                sampled = model.arx5_action_flow.sample(context, steps=args.flow_steps)
        for weight in args.anchor_weights:
            latent = (
                anchor
                if weight == 1.0
                else sampled
                if weight == 0.0
                else sampled * (1.0 - weight) + anchor * weight
            )
            predicted = model.arx5_action_codec.decode(latent)
            native_prediction = predicted * action_std + action_mean
            if gripper_calibration is not None:
                native_prediction = native_prediction.clone()
                if gripper_calibration["type"] == "affine":
                    native_prediction[..., 6] = (
                        native_prediction[..., 6] * gripper_calibration["scale"]
                        + gripper_calibration["bias"]
                    )
                elif gripper_calibration["type"] == "state_conditioned_affine":
                    features = {
                        "prediction": native_prediction[..., 6],
                        "current_gripper": current_action[:, None, 6],
                        "current_gripper_velocity": current_velocity[:, None, 6],
                        "bias": torch.ones_like(native_prediction[..., 6]),
                    }
                    native_prediction[..., 6] = sum(
                        coefficient * features[name]
                        for name, coefficient in zip(
                            gripper_calibration["feature_names"],
                            gripper_calibration["coefficients"],
                        )
                    )
                elif gripper_calibration["type"] == "state_conditioned_mlp":
                    state_features = native_state[:, -1, None, :].expand(
                        -1, native_prediction.shape[1], -1
                    )
                    features = torch.cat((native_prediction, state_features), dim=-1)
                    feature_mean = torch.tensor(
                        gripper_calibration["feature_mean"], device=device, dtype=features.dtype
                    )
                    feature_std = torch.tensor(
                        gripper_calibration["feature_std"], device=device, dtype=features.dtype
                    )
                    hidden = (features - feature_mean) / feature_std
                    for layer in gripper_calibration["layers"]:
                        layer_weight = torch.tensor(
                            layer["weight"], device=device, dtype=hidden.dtype
                        )
                        layer_bias = torch.tensor(
                            layer["bias"], device=device, dtype=hidden.dtype
                        )
                        hidden = torch.nn.functional.linear(
                            hidden, layer_weight, layer_bias
                        )
                        if layer["activation"] == "gelu":
                            hidden = torch.nn.functional.gelu(hidden)
                        elif layer["activation"] != "identity":
                            raise ValueError("unsupported MLP calibration activation")
                    residual = hidden.squeeze(-1)
                    base = (
                        current_action[:, None, 6]
                        if gripper_calibration["base"] == "current_gripper"
                        else native_prediction[..., 6]
                    )
                    native_prediction[..., 6] = (base + residual).clamp(
                        gripper_calibration["minimum"], gripper_calibration["maximum"]
                    )
                elif gripper_calibration["type"] in {
                    "state_conditioned_mlp_ensemble",
                    "phase_conditioned_gripper_mlp_ensemble",
                }:
                    original_prediction = native_prediction.clone()
                    member_predictions = []
                    for member in gripper_calibration["members"]:
                        state_features = native_state[:, -1, None, :].expand(
                            -1, original_prediction.shape[1], -1
                        )
                        features = torch.cat((original_prediction, state_features), dim=-1)
                        feature_mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        feature_std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - feature_mean) / feature_std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(
                                hidden, layer_weight, layer_bias
                            )
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported MLP calibration activation")
                        base = (
                            current_action[:, None, 6]
                            if member["base"] == "current_gripper"
                            else original_prediction[..., 6]
                        )
                        member_predictions.append(
                            (base + hidden.squeeze(-1)).clamp(
                                float(member["minimum"]), float(member["maximum"])
                            )
                        )
                    if gripper_calibration["type"] == "state_conditioned_mlp_ensemble":
                        weights = torch.tensor(
                            gripper_calibration["weights"], device=device, dtype=features.dtype
                        )
                        weights = weights / weights.sum()
                        native_prediction[..., 6] = sum(
                            member * coefficient
                            for member, coefficient in zip(member_predictions, weights)
                        )
                    else:
                        classifier = gripper_calibration["phase_classifier"]
                        if classifier is None:
                            world = model.predict_arx5_world(context, anchor)
                            phase_index = world["phase_logits"][:, 0].argmax(dim=-1)
                        else:
                            raise ValueError("phase classifier is not supported for this fast sweep")
                        phase_weights = torch.tensor(
                            gripper_calibration["phase_weights"],
                            device=device,
                            dtype=features.dtype,
                        )[phase_index]
                        phase_weights = phase_weights / phase_weights.sum(dim=-1, keepdim=True)
                        stacked = torch.stack(member_predictions, dim=-1)
                        native_prediction[..., 6] = (
                            stacked * phase_weights[:, None, :]
                        ).sum(dim=-1)
                elif gripper_calibration["type"] == "state_conditioned_action_mlp":
                    original_prediction = native_prediction.clone()
                    state_features = native_state[:, -1, None, :].expand(
                        -1, original_prediction.shape[1], -1
                    )
                    features = torch.cat((original_prediction, state_features), dim=-1)
                    feature_mean = torch.tensor(
                        gripper_calibration["feature_mean"], device=device, dtype=features.dtype
                    )
                    feature_std = torch.tensor(
                        gripper_calibration["feature_std"], device=device, dtype=features.dtype
                    )
                    hidden = (features - feature_mean) / feature_std
                    for layer in gripper_calibration["layers"]:
                        layer_weight = torch.tensor(
                            layer["weight"], device=device, dtype=hidden.dtype
                        )
                        layer_bias = torch.tensor(
                            layer["bias"], device=device, dtype=hidden.dtype
                        )
                        hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                        if layer["activation"] == "gelu":
                            hidden = torch.nn.functional.gelu(hidden)
                        elif layer["activation"] != "identity":
                            raise ValueError("unsupported action MLP calibration activation")
                    output_scale = torch.tensor(
                        gripper_calibration["output_scale"], device=device, dtype=hidden.dtype
                    )
                    minimum = torch.tensor(
                        gripper_calibration["minimum"], device=device, dtype=hidden.dtype
                    )
                    maximum = torch.tensor(
                        gripper_calibration["maximum"], device=device, dtype=hidden.dtype
                    )
                    native_prediction = torch.maximum(
                        torch.minimum(original_prediction + hidden * output_scale, maximum),
                        minimum,
                    )
                elif gripper_calibration["type"] == "state_conditioned_action_mlp_ensemble":
                    original_prediction = native_prediction.clone()
                    member_predictions = []
                    for member in gripper_calibration["members"]:
                        state_features = native_state[:, -1, None, :].expand(
                            -1, original_prediction.shape[1], -1
                        )
                        features = torch.cat((original_prediction, state_features), dim=-1)
                        mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported action MLP calibration activation")
                        scale = torch.tensor(
                            member["output_scale"], device=device, dtype=hidden.dtype
                        )
                        minimum = torch.tensor(
                            member["minimum"], device=device, dtype=hidden.dtype
                        )
                        maximum = torch.tensor(
                            member["maximum"], device=device, dtype=hidden.dtype
                        )
                        member_predictions.append(
                            torch.maximum(
                                torch.minimum(original_prediction + hidden * scale, maximum),
                                minimum,
                            )
                        )
                    weights = torch.tensor(
                        gripper_calibration["weights"], device=device, dtype=features.dtype
                    )
                    weights = weights / weights.sum()
                    native_prediction = sum(
                        member * coefficient
                        for member, coefficient in zip(member_predictions, weights)
                    )
                elif gripper_calibration["type"] == "plan_history_conditioned_action_mlp":
                    original_prediction = native_prediction.clone()
                    features = torch.cat(
                        (original_prediction.flatten(1), native_state.flatten(1)), dim=-1
                    )
                    if len(gripper_calibration["feature_mean"]) == 902:
                        features = torch.cat((context, features), dim=-1)
                    mean = torch.tensor(
                        gripper_calibration["feature_mean"], device=device, dtype=features.dtype
                    )
                    std = torch.tensor(
                        gripper_calibration["feature_std"], device=device, dtype=features.dtype
                    )
                    hidden = (features - mean) / std
                    for layer in gripper_calibration["layers"]:
                        layer_weight = torch.tensor(
                            layer["weight"], device=device, dtype=hidden.dtype
                        )
                        layer_bias = torch.tensor(
                            layer["bias"], device=device, dtype=hidden.dtype
                        )
                        hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                        if layer["activation"] == "gelu":
                            hidden = torch.nn.functional.gelu(hidden)
                        elif layer["activation"] != "identity":
                            raise ValueError("unsupported plan/history MLP activation")
                    scale = torch.tensor(
                        gripper_calibration["output_scale"], device=device, dtype=hidden.dtype
                    )
                    minimum = torch.tensor(
                        gripper_calibration["minimum"], device=device, dtype=hidden.dtype
                    )
                    maximum = torch.tensor(
                        gripper_calibration["maximum"], device=device, dtype=hidden.dtype
                    )
                    native_prediction[:, 0] = torch.maximum(
                        torch.minimum(original_prediction[:, 0] + hidden * scale, maximum),
                        minimum,
                    )
                elif gripper_calibration["type"] == "plan_history_conditioned_action_mlp_ensemble":
                    original_prediction = native_prediction.clone()
                    features = torch.cat(
                        (original_prediction.flatten(1), native_state.flatten(1)), dim=-1
                    )
                    member_predictions = []
                    for member in gripper_calibration["members"]:
                        mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported plan/history MLP activation")
                        scale = torch.tensor(
                            member["output_scale"], device=device, dtype=hidden.dtype
                        )
                        minimum = torch.tensor(
                            member["minimum"], device=device, dtype=hidden.dtype
                        )
                        maximum = torch.tensor(
                            member["maximum"], device=device, dtype=hidden.dtype
                        )
                        member_predictions.append(
                            torch.maximum(
                                torch.minimum(original_prediction[:, 0] + hidden * scale, maximum),
                                minimum,
                            )
                        )
                    weights = torch.tensor(
                        gripper_calibration["weights"], device=device, dtype=features.dtype
                    )
                    weights = weights / weights.sum()
                    native_prediction[:, 0] = sum(
                        member * coefficient
                        for member, coefficient in zip(member_predictions, weights)
                    )
                elif gripper_calibration["type"] == "mixed_action_mlp_ensemble":
                    original_prediction = native_prediction.clone()
                    member_predictions = []
                    for member in gripper_calibration["members"]:
                        if member["type"] == "state_conditioned_action_mlp":
                            features = torch.cat(
                                (original_prediction[:, 0], native_state[:, -1]), dim=-1
                            )
                        else:
                            features = torch.cat(
                                (original_prediction.flatten(1), native_state.flatten(1)),
                                dim=-1,
                            )
                        mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported mixed action MLP activation")
                        scale = torch.tensor(
                            member["output_scale"], device=device, dtype=hidden.dtype
                        )
                        minimum = torch.tensor(
                            member["minimum"], device=device, dtype=hidden.dtype
                        )
                        maximum = torch.tensor(
                            member["maximum"], device=device, dtype=hidden.dtype
                        )
                        member_predictions.append(
                            torch.maximum(
                                torch.minimum(original_prediction[:, 0] + hidden * scale, maximum),
                                minimum,
                            )
                        )
                    weights = torch.tensor(
                        gripper_calibration["weights"], device=device, dtype=features.dtype
                    )
                    weights = weights / weights.sum()
                    native_prediction[:, 0] = sum(
                        member * coefficient
                        for member, coefficient in zip(member_predictions, weights)
                    )
                elif gripper_calibration["type"] == "per_dimension_mixed_action":
                    original_prediction = native_prediction.clone()
                    outputs = {}
                    for member in gripper_calibration["members"]:
                        if member["type"] == "state_conditioned_action_mlp":
                            features = torch.cat(
                                (original_prediction[:, 0], native_state[:, -1]), dim=-1
                            )
                        else:
                            features = torch.cat(
                                (original_prediction.flatten(1), native_state.flatten(1)),
                                dim=-1,
                            )
                        mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported per-dimension mixer activation")
                        scale = torch.tensor(
                            member["output_scale"], device=device, dtype=hidden.dtype
                        )
                        minimum = torch.tensor(
                            member["minimum"], device=device, dtype=hidden.dtype
                        )
                        maximum = torch.tensor(
                            member["maximum"], device=device, dtype=hidden.dtype
                        )
                        outputs[member["type"]] = torch.maximum(
                            torch.minimum(original_prediction[:, 0] + hidden * scale, maximum),
                            minimum,
                        )
                    alpha = torch.tensor(
                        gripper_calibration["state_weights"],
                        device=device,
                        dtype=original_prediction.dtype,
                    )
                    native_prediction[:, 0] = (
                        alpha * outputs["state_conditioned_action_mlp"]
                        + (1.0 - alpha) * outputs["plan_history_conditioned_action_mlp"]
                    )
                elif gripper_calibration["type"] == "phase_conditioned_mixed_action":
                    original_prediction = native_prediction.clone()
                    outputs = {}
                    for member in gripper_calibration["members"]:
                        if member["type"] == "state_conditioned_action_mlp":
                            features = torch.cat(
                                (original_prediction[:, 0], native_state[:, -1]), dim=-1
                            )
                        else:
                            features = torch.cat(
                                (original_prediction.flatten(1), native_state.flatten(1)), dim=-1
                            )
                        mean = torch.tensor(member["feature_mean"], device=device, dtype=features.dtype)
                        std = torch.tensor(member["feature_std"], device=device, dtype=features.dtype)
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(layer["weight"], device=device, dtype=hidden.dtype)
                            layer_bias = torch.tensor(layer["bias"], device=device, dtype=hidden.dtype)
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported phase mixer member activation")
                        scale = torch.tensor(member["output_scale"], device=device, dtype=hidden.dtype)
                        minimum = torch.tensor(member["minimum"], device=device, dtype=hidden.dtype)
                        maximum = torch.tensor(member["maximum"], device=device, dtype=hidden.dtype)
                        outputs[member["type"]] = torch.maximum(
                            torch.minimum(original_prediction[:, 0] + hidden * scale, maximum), minimum
                        )
                    classifier = gripper_calibration["phase_classifier"]
                    if classifier is None:
                        world = model.predict_arx5_world(context, anchor)
                        phase_index = world["phase_logits"][:, 0].argmax(dim=-1)
                    else:
                        mean = torch.tensor(
                            classifier["feature_mean"], device=device, dtype=context.dtype
                        )
                        std = torch.tensor(
                            classifier["feature_std"], device=device, dtype=context.dtype
                        )
                        phase_hidden = (context - mean) / std
                        for layer in classifier["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=phase_hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=phase_hidden.dtype
                            )
                            phase_hidden = torch.nn.functional.linear(
                                phase_hidden, layer_weight, layer_bias
                            )
                            if layer["activation"] == "gelu":
                                phase_hidden = torch.nn.functional.gelu(phase_hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported phase classifier activation")
                        phase_index = phase_hidden.argmax(dim=-1)
                    phase_weights = torch.tensor(
                        gripper_calibration["phase_state_weights"],
                        device=device,
                        dtype=original_prediction.dtype,
                    )
                    alpha = phase_weights[phase_index]
                    native_prediction[:, 0] = (
                        alpha * outputs["state_conditioned_action_mlp"]
                        + (1.0 - alpha) * outputs["plan_history_conditioned_action_mlp"]
                    )
                elif gripper_calibration["type"] == "gated_mixed_action":
                    original_prediction = native_prediction.clone()
                    outputs = {}
                    plan_history_features = torch.cat(
                        (original_prediction.flatten(1), native_state.flatten(1)), dim=-1
                    )
                    gate_features = plan_history_features
                    if len(gripper_calibration["feature_mean"]) == 902:
                        gate_features = torch.cat((context, gate_features), dim=-1)
                    for member in gripper_calibration["members"]:
                        if member["type"] == "state_conditioned_action_mlp":
                            features = torch.cat(
                                (original_prediction[:, 0], native_state[:, -1]), dim=-1
                            )
                        else:
                            features = plan_history_features
                        mean = torch.tensor(
                            member["feature_mean"], device=device, dtype=features.dtype
                        )
                        std = torch.tensor(
                            member["feature_std"], device=device, dtype=features.dtype
                        )
                        hidden = (features - mean) / std
                        for layer in member["layers"]:
                            layer_weight = torch.tensor(
                                layer["weight"], device=device, dtype=hidden.dtype
                            )
                            layer_bias = torch.tensor(
                                layer["bias"], device=device, dtype=hidden.dtype
                            )
                            hidden = torch.nn.functional.linear(hidden, layer_weight, layer_bias)
                            if layer["activation"] == "gelu":
                                hidden = torch.nn.functional.gelu(hidden)
                            elif layer["activation"] != "identity":
                                raise ValueError("unsupported gated mixer member activation")
                        scale = torch.tensor(
                            member["output_scale"], device=device, dtype=hidden.dtype
                        )
                        minimum = torch.tensor(
                            member["minimum"], device=device, dtype=hidden.dtype
                        )
                        maximum = torch.tensor(
                            member["maximum"], device=device, dtype=hidden.dtype
                        )
                        outputs[member["type"]] = torch.maximum(
                            torch.minimum(original_prediction[:, 0] + hidden * scale, maximum),
                            minimum,
                        )
                    mean = torch.tensor(
                        gripper_calibration["feature_mean"],
                        device=device,
                        dtype=gate_features.dtype,
                    )
                    std = torch.tensor(
                        gripper_calibration["feature_std"],
                        device=device,
                        dtype=gate_features.dtype,
                    )
                    alpha = (gate_features - mean) / std
                    for layer in gripper_calibration["layers"]:
                        layer_weight = torch.tensor(
                            layer["weight"], device=device, dtype=alpha.dtype
                        )
                        layer_bias = torch.tensor(
                            layer["bias"], device=device, dtype=alpha.dtype
                        )
                        alpha = torch.nn.functional.linear(alpha, layer_weight, layer_bias)
                        if layer["activation"] == "gelu":
                            alpha = torch.nn.functional.gelu(alpha)
                        elif layer["activation"] == "sigmoid":
                            alpha = torch.sigmoid(alpha)
                        else:
                            raise ValueError("unsupported gated mixer activation")
                    gate_center = torch.tensor(
                        gripper_calibration["gate_center"],
                        device=device,
                        dtype=alpha.dtype,
                    )
                    alpha = gate_center + gripper_calibration["gate_strength"] * (
                        alpha - gate_center
                    )
                    native_prediction[:, 0] = (
                        alpha * outputs["state_conditioned_action_mlp"]
                        + (1.0 - alpha) * outputs["plan_history_conditioned_action_mlp"]
                    )
                else:
                    centres = torch.tensor(
                        gripper_calibration["centres"],
                        device=device,
                        dtype=native_prediction.dtype,
                    )
                    indices = (
                        native_prediction[..., 6, None] - centres
                    ).abs().argmin(dim=-1)
                    native_prediction[..., 6] = centres[indices]
                predicted = predicted.clone()
                if gripper_calibration["type"] in {
                    "state_conditioned_action_mlp",
                    "state_conditioned_action_mlp_ensemble",
                    "plan_history_conditioned_action_mlp",
                    "plan_history_conditioned_action_mlp_ensemble",
                    "mixed_action_mlp_ensemble",
                    "per_dimension_mixed_action",
                    "phase_conditioned_mixed_action",
                    "gated_mixed_action",
                }:
                    predicted = (native_prediction - action_mean) / action_std
                else:
                    predicted[..., 6] = (
                        native_prediction[..., 6] - action_mean[6]
                    ) / action_std[6]
            normalized_error = (predicted - target).abs()
            native_error = (native_prediction - target_native).abs()
            accumulate_record(
                accumulators[weight],
                normalized_error=normalized_error,
                native_error=native_error,
                episode_names=raw["episode_name"],
                robot_ids=raw["robot_id"],
                tasks=raw["task_instruction"],
                phases=batch["phase_labels"][:, 0].tolist(),
            )
            if args.primary_only:
                continue
            for max_joint_step in args.max_joint_step_sweep:
                deployed = native_prediction[:, 0].clone()
                deployed[:, :6] = torch.maximum(
                    torch.minimum(
                        deployed[:, :6], current_action[:, :6] + max_joint_step
                    ),
                    current_action[:, :6] - max_joint_step,
                )
                deployed[:, 6] = deployed[:, 6].clamp(
                    action_mean[6] - 5.0 * action_std[6],
                    action_mean[6] + 5.0 * action_std[6],
                )
                deployed_normalized = (deployed - action_mean) / action_std
                deployed_normalized_error = (
                    deployed_normalized - target[:, 0]
                ).abs()[:, None]
                deployed_native_error = (
                    deployed - target_native[:, 0]
                ).abs()[:, None]
                accumulate_record(
                    deployment_accumulators[weight][max_joint_step],
                    normalized_error=deployed_normalized_error,
                    native_error=deployed_native_error,
                    episode_names=raw["episode_name"],
                    robot_ids=raw["robot_id"],
                    tasks=raw["task_instruction"],
                )
                if motion_indices and not args.deployment_only:
                    accumulate_record(
                        deployment_motion_accumulators[weight][max_joint_step],
                        normalized_error=deployed_normalized_error[motion_mask],
                        native_error=deployed_native_error[motion_mask],
                        episode_names=motion_episode_names,
                        robot_ids=motion_robot_ids,
                        tasks=motion_tasks,
                    )
            if motion_indices and not args.deployment_only:
                accumulate_record(
                    motion_accumulators[weight],
                    normalized_error=normalized_error[motion_mask],
                    native_error=native_error[motion_mask],
                    episode_names=motion_episode_names,
                    robot_ids=motion_robot_ids,
                    tasks=motion_tasks,
                )

        if args.primary_only or args.deployment_only:
            continue
        time_offsets = (
            torch.arange(1, model.horizon + 1, device=device, dtype=current_action.dtype)
            * duration
        )
        baseline_predictions = {
            "hold_current_action": current_action[:, None, :].expand_as(target_native),
            "state_velocity_extrapolation": current_action[:, None, :]
            + current_velocity[:, None, :] * time_offsets[None, :, None],
        }
        for name, native_prediction in baseline_predictions.items():
            normalized_prediction = (native_prediction - action_mean) / action_std
            accumulate_record(
                baseline_accumulators[name],
                normalized_error=(normalized_prediction - target).abs(),
                native_error=(native_prediction - target_native).abs(),
                episode_names=raw["episode_name"],
                robot_ids=raw["robot_id"],
                tasks=raw["task_instruction"],
            )
            if motion_indices:
                accumulate_record(
                    motion_baseline_accumulators[name],
                    normalized_error=(normalized_prediction - target).abs()[motion_mask],
                    native_error=(native_prediction - target_native).abs()[motion_mask],
                    episode_names=motion_episode_names,
                    robot_ids=motion_robot_ids,
                    tasks=motion_tasks,
                )

    results = {
        str(weight): render_record(record) for weight, record in accumulators.items()
    }
    baselines = {} if (args.primary_only or args.deployment_only) else {
        name: render_record(record)
        for name, record in baseline_accumulators.items()
    }
    motion_conditioned = {} if (args.primary_only or args.deployment_only) else {
        "definition": {
            "joint_displacement_radians": args.motion_joint_threshold,
            "gripper_displacement_metres": args.motion_gripper_threshold,
            "rule": "maximum demonstrated displacement from the current action exceeds either threshold",
        },
        "windows": motion_windows,
        "fraction": motion_windows / evaluated_windows if evaluated_windows else 0.0,
        "results": {
            str(weight): render_record(record)
            for weight, record in motion_accumulators.items()
        }
        if motion_windows and not args.deployment_only
        else {},
        "baselines": {
            name: render_record(record)
            for name, record in motion_baseline_accumulators.items()
        }
        if motion_windows and not args.deployment_only
        else {},
    }
    deployment_first_step_sweep = {} if args.primary_only else {
        "gripper_clip_standard_deviations": 5.0,
        "results": {
            str(weight): {
                str(step): render_record(record)
                for step, record in step_records.items()
            }
            for weight, step_records in deployment_accumulators.items()
        },
        "motion_conditioned_results": {
            str(weight): {
                str(step): render_record(record)
                for step, record in step_records.items()
            }
            for weight, step_records in deployment_motion_accumulators.items()
        }
        if motion_windows and not args.deployment_only
        else {},
    }
    payload = {
        "schema": "sparseroute-wam.ei-arx5-offline-evaluation.v1",
        "split": args.split,
        "flow_steps": args.flow_steps,
        "state_mode": args.state_mode,
        "gripper_calibration": gripper_calibration,
        "cached_episodes": len(dataset.episodes),
        "windows": evaluated_windows,
        "results": results,
        "baselines": baselines,
        "motion_conditioned": motion_conditioned,
        "deployment_first_step_sweep": deployment_first_step_sweep,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
