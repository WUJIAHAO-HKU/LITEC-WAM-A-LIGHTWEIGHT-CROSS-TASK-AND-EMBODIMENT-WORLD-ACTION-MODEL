"""Windowed RGB-D-relocated one-shot Plug regrasp for RLBench."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .plug_carry_offset import (
    PlugCarryCorrectedTrajectoryRoute,
    silver_plug_tip_measurement,
)
from .rlbench_trajectory_route import quaternion_rotation_matrix_xyzw


class PlugVisualRegraspV2TrajectoryRoute(PlugCarryCorrectedTrajectoryRoute):
    """Relocate a failed Plug grasp throughout the open-gripper approach window."""

    def configure_plug_carry_offset(self, path: Path | str) -> None:
        super().configure_plug_carry_offset(path)
        self.plug_tip_absence_count = 0
        self.plug_visual_regrasp_used = False
        self.plug_visual_regrasp_offsets: list[np.ndarray] = []
        self.plug_visual_regrasp_alignment_applied = False
        self.plug_visual_regrasp_probe_count = 0

    def reset(self) -> None:
        super().reset()
        self.plug_tip_absence_count = 0
        self.plug_visual_regrasp_used = False
        self.plug_visual_regrasp_offsets = []
        self.plug_visual_regrasp_alignment_applied = False
        self.plug_visual_regrasp_probe_count = 0

    def maybe_recover_failed_plug_grasp(
        self,
        wrist_rgb: np.ndarray,
        wrist_points: np.ndarray | None,
        current_pose: np.ndarray,
        front_rgb: np.ndarray | None = None,
        front_points: np.ndarray | None = None,
        current_gripper: float | None = None,
    ) -> bool:
        recovered = super().maybe_recover_failed_plug_grasp(
            wrist_rgb, wrist_points, current_pose,
            front_rgb, front_points, current_gripper,
        )
        if recovered:
            self.plug_tip_absence_count = 0
            return True
        if self.selected_task != "plug_charger_in_power_supply" or self.selected is None:
            return False
        pose = np.asarray(current_pose, np.float32).reshape(-1)
        if pose.size < 7 or not np.all(np.isfinite(pose[:7])) or wrist_points is None:
            return False
        reference_model = getattr(self, "plug_carry_offset_reference", None)
        reference = None if reference_model is None else reference_model.for_path(self.selected.path)
        if reference is None:
            return False

        # Phase735 sampled only while plug_recovery_phase == "approach".  The
        # action generator can clear that phase on the same tick that reaches
        # alignment, leaving fewer than the required three observations.  Use
        # the explicit rewind cursor window instead: it is task-isolated,
        # observable at runtime, and remains valid across the open/approach/
        # reached phase transition.  Three recent frames suppress depth noise.
        alignment = self.selected.alignment_index
        in_regrasp_window = max(0, alignment - 18) <= self.cursor <= alignment
        if (
            self.plug_visual_regrasp_used
            and not self.plug_visual_regrasp_alignment_applied
            and in_regrasp_window
            and current_gripper is not None and float(current_gripper) >= 0.5
        ):
            self.plug_visual_regrasp_probe_count += 1
            tip = silver_plug_tip_measurement(wrist_rgb, wrist_points, pose[:3])
            if tip is not None:
                rotation = quaternion_rotation_matrix_xyzw(
                    self.selected.ee_pose[alignment, 3:7]
                )
                desired_ee = tip - rotation @ reference
                candidate = desired_ee - self.selected.ee_pose[alignment, :3]
                if np.all(np.isfinite(candidate)):
                    self.plug_visual_regrasp_offsets.append(candidate.astype(np.float32))
                if len(self.plug_visual_regrasp_offsets) >= 3:
                    proposed = np.median(
                        np.stack(self.plug_visual_regrasp_offsets[-5:]), axis=0
                    )
                    delta = proposed - self.selected.translation_offset
                    norm = float(np.linalg.norm(delta))
                    if norm <= 0.04:
                        self.selected = replace(
                            self.selected, translation_offset=proposed.astype(np.float32)
                        )
                        self.plug_visual_regrasp_alignment_applied = True
                        print(
                            "[eiwam-rlbench] silver-tip visual plug regrasp alignment "
                            f"delta={delta.tolist()} offset={proposed.tolist()}",
                            flush=True,
                        )
                    elif self.plug_visual_regrasp_probe_count <= 5:
                        print(
                            "[eiwam-rlbench] silver-tip visual plug regrasp rejected "
                            f"reason=shift_cap delta_norm={norm:.6f}",
                            flush=True,
                        )
            elif self.plug_visual_regrasp_probe_count in (1, 3, 6):
                print(
                    "[eiwam-rlbench] silver-tip visual plug regrasp probe "
                    f"detected=false phase={self.plug_recovery_phase} "
                    f"cursor={self.cursor} alignment={alignment}",
                    flush=True,
                )

        if (
            current_gripper is None or float(current_gripper) >= 0.5
            or not self.grasp_dwell_complete
            or self.plug_visual_regrasp_used
            or self.plug_carry_endpoint_correction_applied
        ):
            self.plug_tip_absence_count = 0
            return False
        release = np.flatnonzero(
            (self.selected.gripper[:-1] < 0.5)
            & (self.selected.gripper[1:] >= 0.5)
        )
        release_index = int(release[0]) if release.size else len(self.selected.ee_pose) - 1
        lower = self.selected.alignment_index + 4
        upper = max(lower, release_index - 8)
        if not lower <= self.cursor <= upper:
            self.plug_tip_absence_count = 0
            return False
        if silver_plug_tip_measurement(wrist_rgb, wrist_points, pose[:3]) is not None:
            self.plug_tip_absence_count = 0
            return False
        self.plug_tip_absence_count += 1
        if self.plug_tip_absence_count < 3:
            return False
        self.cursor = max(0, self.selected.alignment_index - 16)
        self.grasp_dwell_count = 0
        self.grasp_dwell_complete = False
        self.insertion_dwell_count = 0
        self.insertion_dwell_complete = False
        self.endpoint_release_complete = False
        self.plug_recovery_phase = "open"
        self.plug_tip_absence_count = 0
        self.plug_visual_regrasp_used = True
        self.plug_visual_regrasp_offsets = []
        self.plug_visual_regrasp_alignment_applied = False
        self.plug_visual_regrasp_probe_count = 0
        self.plug_carry_live_offsets = []
        self.plug_carry_endpoint_correction_applied = False
        print("[eiwam-rlbench] silver-tip absence triggered visual plug regrasp", flush=True)
        return True
