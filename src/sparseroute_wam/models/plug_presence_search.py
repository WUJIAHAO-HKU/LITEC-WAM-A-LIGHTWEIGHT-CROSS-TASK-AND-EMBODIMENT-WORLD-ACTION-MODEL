"""Silver-tip-gated bounded grasp search for RLBench Plug."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .plug_carry_offset import (
    PlugCarryCorrectedTrajectoryRoute,
    silver_plug_tip_measurement,
)


class PlugPresenceSearchTrajectoryRoute(PlugCarryCorrectedTrajectoryRoute):
    """Search a train-scale grasp neighborhood only while carry is absent."""

    _SEARCH = np.asarray(
        [[0.0, -0.005, 0.0], [0.0, 0.005, 0.0],
         [-0.005, 0.0, 0.0], [0.005, 0.0, 0.0]],
        dtype=np.float32,
    )

    def configure_plug_carry_offset(self, path: Path | str) -> None:
        super().configure_plug_carry_offset(path)
        self.plug_tip_absence_count = 0
        self.plug_presence_search_index = 0
        self.plug_presence_base_translation: np.ndarray | None = None

    def reset(self) -> None:
        super().reset()
        self.plug_tip_absence_count = 0
        self.plug_presence_search_index = 0
        self.plug_presence_base_translation = None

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
        if (
            self.selected_task != "plug_charger_in_power_supply"
            or self.selected is None
            or wrist_points is None
            or current_gripper is None
            or float(current_gripper) >= 0.5
            or not self.grasp_dwell_complete
            or self.plug_carry_endpoint_correction_applied
            or self.plug_presence_search_index >= len(self._SEARCH)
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
        pose = np.asarray(current_pose, np.float32).reshape(-1)
        if pose.size < 7 or not np.all(np.isfinite(pose[:7])):
            self.plug_tip_absence_count = 0
            return False
        if silver_plug_tip_measurement(wrist_rgb, wrist_points, pose[:3]) is not None:
            self.plug_tip_absence_count = 0
            return False
        self.plug_tip_absence_count += 1
        if self.plug_tip_absence_count < 3:
            return False
        if self.plug_presence_base_translation is None:
            self.plug_presence_base_translation = self.selected.translation_offset.copy()
        correction = self._SEARCH[self.plug_presence_search_index]
        self.plug_presence_search_index += 1
        self.selected = replace(
            self.selected,
            translation_offset=(self.plug_presence_base_translation + correction).astype(np.float32),
        )
        self.cursor = max(0, self.selected.alignment_index - 14)
        self.grasp_dwell_count = 0
        self.grasp_dwell_complete = False
        self.insertion_dwell_count = 0
        self.insertion_dwell_complete = False
        self.endpoint_release_complete = False
        self.plug_recovery_phase = "open"
        self.plug_tip_absence_count = 0
        self.plug_carry_live_offsets = []
        self.plug_carry_endpoint_correction_applied = False
        print(
            "[eiwam-rlbench] silver-tip absence bounded plug grasp search "
            f"attempt={self.plug_presence_search_index} correction={correction.tolist()}",
            flush=True,
        )
        return True
