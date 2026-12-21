#!/usr/bin/env python3
"""Official Table30-v2 entry point for the unified prompt-routed EI-WAM ARX5 model."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


PAPER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PAPER_ROOT / "src"))
sys.path.insert(0, str(PAPER_ROOT / "scripts"))

from robot.interface_client import InterfaceClient  # noqa: E402
from robot.job_worker import job_loop  # noqa: E402
from run_eiwam_robochallenge_table30_v2 import (  # noqa: E402
    GPUClient,
    PromptRoutedEIWAMARX5Policy,
    project_path,
)


DEFAULT_ADAPTER_MAP = Path(
    "results/phase72_eiwam_full_arx5_selection/task_adapter_map.json"
)
DEFAULT_CALIBRATION_MAP = Path(
    "results/phase72_eiwam_full_arx5_selection/task_gripper_calibration_map.json"
)
DEFAULT_MANIFEST = Path("manifests/robochallenge_arx5_eiwam_v4_7tasks.json")


class DefaultPolicy(PromptRoutedEIWAMARX5Policy):
    """Compatibility name expected by the official ``test.py`` script."""

    def __init__(
        self,
        checkpoint_path: str,
        *,
        adapter_map: str | Path = DEFAULT_ADAPTER_MAP,
        calibration_map: str | Path = DEFAULT_CALIBRATION_MAP,
        manifest: str | Path = DEFAULT_MANIFEST,
        flow_steps: int = 12,
        max_joint_step: float = 0.08,
        execution_horizon: int = 1,
        trajectory_recovery_root: str | Path | None = None,
    ) -> None:
        super().__init__(
            base_checkpoint=project_path(checkpoint_path),
            adapter_map=project_path(adapter_map),
            calibration_map=project_path(calibration_map),
            manifest=project_path(manifest),
            flow_steps=flow_steps,
            anchor_weight=None,
            execution_horizon=execution_horizon,
            max_joint_step=max_joint_step,
            trajectory_recovery_root=(
                None
                if trajectory_recovery_root is None
                else project_path(trajectory_recovery_root)
            ),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--user_token",
        default=os.environ.get("ROBOCHALLENGE_USER_TOKEN"),
        help="RoboChallenge user token; prefer ROBOCHALLENGE_USER_TOKEN.",
    )
    parser.add_argument(
        "--submission_id",
        default=os.environ.get("ROBOCHALLENGE_SUBMISSION_ID"),
        help="One scored seven-task ARX5 SubmissionId.",
    )
    parser.add_argument("--checkpoint", required=True, help="Frozen shared base checkpoint.")
    parser.add_argument("--adapter_map", default=str(DEFAULT_ADAPTER_MAP))
    parser.add_argument("--calibration_map", default=str(DEFAULT_CALIBRATION_MAP))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--flow_steps", type=int, default=12)
    parser.add_argument("--max_joint_step", type=float, default=0.08)
    parser.add_argument("--execution_horizon", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--trajectory_recovery_root", default=None)
    parser.add_argument(
        "--log_file",
        default=str(PAPER_ROOT / "results" / "official_scored_table30_v2.log"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.user_token or not args.submission_id:
        raise SystemExit("user token and the single scored SubmissionId are required")
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s:%(message)s",
    )
    policy = DefaultPolicy(
        args.checkpoint,
        adapter_map=args.adapter_map,
        calibration_map=args.calibration_map,
        manifest=args.manifest,
        flow_steps=args.flow_steps,
        max_joint_step=args.max_joint_step,
        execution_horizon=args.execution_horizon,
        trajectory_recovery_root=args.trajectory_recovery_root,
    )
    job_loop(
        InterfaceClient(args.user_token),
        GPUClient(policy),
        args.submission_id,
        [224, 224],
        ["cam_global", "cam_arm", "cam_side"],
        "leftjoint",
        policy.duration,
    )


if __name__ == "__main__":
    main()
