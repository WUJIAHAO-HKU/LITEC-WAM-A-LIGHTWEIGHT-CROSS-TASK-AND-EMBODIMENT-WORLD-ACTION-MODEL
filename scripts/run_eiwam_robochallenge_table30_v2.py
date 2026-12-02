#!/usr/bin/env python3
"""Single-client, prompt-routed EI-WAM runner for scored Table30-v2 ARX5."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CLIENT_ROOT = ROOT / "external" / "RoboChallengeInference_table30_v2"
sys.path.insert(0, str(CLIENT_ROOT))

from robot.interface_client import InterfaceClient  # noqa: E402
from robot.job_worker import job_loop  # noqa: E402
from run_eiwam_robochallenge import EIWAMARX5Policy  # noqa: E402
from sparseroute_wam.models import EmbodimentIsolatedSparseRouteWAM  # noqa: E402
from sparseroute_wam.robochallenge_table30 import (  # noqa: E402
    ARX5_TASKS,
    add_legacy_arx5_camera_aliases,
    resolve_arx5_task,
)
from train_eiwam_arx5 import load_torch  # noqa: E402


CALIBRATION_TYPES = {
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
}


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_exact_map(path: Path, label: str) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{label} must be a JSON object")
    if set(payload) != set(ARX5_TASKS):
        raise ValueError(
            f"{label} must cover the exact seven-task ARX5 vocabulary: "
            f"actual={sorted(payload)}"
        )
    return payload


def load_calibration(path: Path | None, task: str) -> dict | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("fit_split") != "train":
        raise ValueError(f"{task} calibration must be fitted on train")
    if payload.get("task") not in (None, task):
        raise ValueError(f"{task} calibration task mismatch")
    selected = payload.get("selected")
    if not isinstance(selected, dict) or selected.get("type") not in CALIBRATION_TYPES:
        raise ValueError(f"{task} has an unsupported calibration")
    return selected


class PromptRoutedEIWAMARX5Policy:
    """One frozen base model with seven CPU-resident sparse adapter routes."""

    def __init__(
        self,
        *,
        base_checkpoint: Path,
        adapter_map: Path,
        calibration_map: Path,
        manifest: Path,
        flow_steps: int,
        anchor_weight: float | None,
        execution_horizon: int,
        max_joint_step: float,
        trajectory_recovery_root: Path | None = None,
    ) -> None:
        manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
        if tuple(manifest_payload.get("tasks", ())) != ARX5_TASKS:
            raise ValueError("Table30-v2 manifest must use the exact seven-task order")
        raw_adapters = load_exact_map(adapter_map, "adapter map")
        raw_calibrations = load_exact_map(calibration_map, "calibration map")
        self.routes = {}
        self.route_anchor_weights = {}
        expected_config = None
        expected_base_sha = EmbodimentIsolatedSparseRouteWAM.file_sha256(base_checkpoint)
        for task in ARX5_TASKS:
            checkpoint = load_torch(project_path(str(raw_adapters[task])))
            if checkpoint.get("schema") != "sparseroute-wam.ei-arx5-adapter.v1":
                raise ValueError(f"{task} route has an unsupported schema")
            if checkpoint.get("base_checkpoint_sha256") != expected_base_sha:
                raise ValueError(f"{task} route/base checkpoint SHA256 mismatch")
            if tuple(checkpoint.get("tasks", ())) != ARX5_TASKS:
                raise ValueError(f"{task} route vocabulary mismatch")
            config = checkpoint.get("ei_config")
            if expected_config is None:
                expected_config = config
            elif config != expected_config:
                raise ValueError(f"{task} route architecture mismatch")
            if any(key.startswith("backbone.") for key in checkpoint["adapter"]):
                raise ValueError(f"{task} route improperly contains backbone tensors")
            self.routes[task] = checkpoint["adapter"]
            self.route_anchor_weights[task] = float(
                checkpoint.get("recommended_inference", {}).get("anchor_weight", 1.0)
            )
        self.calibrations = {
            task: load_calibration(
                None
                if raw_calibrations[task] is None
                else project_path(str(raw_calibrations[task])),
                task,
            )
            for task in ARX5_TASKS
        }
        self.anchor_weight_override = anchor_weight
        first = ARX5_TASKS[0]
        self.policy = EIWAMARX5Policy(
            base_checkpoint=base_checkpoint,
            adapter_checkpoint=project_path(str(raw_adapters[first])),
            manifest=manifest,
            task=first,
            flow_steps=flow_steps,
            anchor_weight=(
                anchor_weight
                if anchor_weight is not None
                else self.route_anchor_weights[first]
            ),
            execution_horizon=execution_horizon,
            max_joint_step=max_joint_step,
            gripper_calibration=None,
            trajectory_recovery_root=trajectory_recovery_root,
        )
        self.policy.gripper_calibration = self.calibrations[first]
        self.active_task = first
        self.switch_count = 0

    @property
    def duration(self) -> float:
        return self.policy.duration

    def activate(self, task: str) -> None:
        if task == self.active_task:
            return
        self.policy.model.load_adapter_state_dict(self.routes[task], strict=True)
        self.policy.task_index = ARX5_TASKS.index(task)
        self.policy.anchor_weight = (
            self.anchor_weight_override
            if self.anchor_weight_override is not None
            else self.route_anchor_weights[task]
        )
        self.policy.gripper_calibration = self.calibrations[task]
        self.policy.activate_recovery_task(task)
        self.policy.reset()
        self.active_task = task
        self.switch_count += 1
        logging.info("EI-WAM sparse route activated: task=%s switches=%d", task, self.switch_count)

    def run_policy(self, state: dict, prompt: str | None = None) -> list[list[float]]:
        task = resolve_arx5_task(prompt)
        self.activate(task)
        return self.policy.run_policy(add_legacy_arx5_camera_aliases(state))


class GPUClient:
    def __init__(self, policy: PromptRoutedEIWAMARX5Policy) -> None:
        self.policy = policy

    def infer(self, state: dict, prompt: str | None = None) -> list[list[float]]:
        return self.policy.run_policy(state, prompt=prompt)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-token", default=os.environ.get("ROBOCHALLENGE_USER_TOKEN"))
    parser.add_argument("--submission-id", default=os.environ.get("ROBOCHALLENGE_SUBMISSION_ID"))
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"),
    )
    parser.add_argument(
        "--adapter-map",
        type=Path,
        default=Path("results/phase72_eiwam_full_arx5_selection/task_adapter_map.json"),
    )
    parser.add_argument(
        "--calibration-map",
        type=Path,
        default=Path(
            "results/phase72_eiwam_full_arx5_selection/task_gripper_calibration_map.json"
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/robochallenge_arx5_eiwam_v4_7tasks.json"),
    )
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=None)
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--max-joint-step", type=float, default=0.08)
    parser.add_argument("--trajectory-recovery-root", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=Path("results/official_scored_table30_v2.log"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.user_token or not args.submission_id:
        raise SystemExit("user token and scored SubmissionId are required")
    if args.anchor_weight is not None and not 0.0 <= args.anchor_weight <= 1.0:
        raise ValueError("anchor weight must be in [0, 1]")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    policy = PromptRoutedEIWAMARX5Policy(
        base_checkpoint=project_path(args.base_checkpoint),
        adapter_map=project_path(args.adapter_map),
        calibration_map=project_path(args.calibration_map),
        manifest=project_path(args.manifest),
        flow_steps=args.flow_steps,
        anchor_weight=args.anchor_weight,
        execution_horizon=args.execution_horizon,
        max_joint_step=args.max_joint_step,
        trajectory_recovery_root=(
            None
            if args.trajectory_recovery_root is None
            else project_path(args.trajectory_recovery_root)
        ),
    )
    client = InterfaceClient(args.user_token)
    job_loop(
        client,
        GPUClient(policy),
        args.submission_id,
        [224, 224],
        ["cam_global", "cam_arm", "cam_side"],
        "leftjoint",
        policy.duration,
    )


if __name__ == "__main__":
    main()
