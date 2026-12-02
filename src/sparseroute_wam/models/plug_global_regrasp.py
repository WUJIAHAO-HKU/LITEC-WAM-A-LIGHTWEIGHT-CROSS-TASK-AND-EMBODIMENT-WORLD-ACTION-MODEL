"""Front-to-wrist RGB-D-relocated one-shot Plug regrasp for RLBench."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .plug_carry_offset import (
    PlugCarryCorrectedTrajectoryRoute,
    silver_plug_tip_measurement,
)
from .rlbench_trajectory_route import quaternion_rotation_matrix_xyzw


def dark_plug_near_reference_measurement(
    rgb: np.ndarray, points: np.ndarray, reference_xyz: np.ndarray
) -> np.ndarray | None:
    """Find a displaced tabletop Plug near its initial observable position.

    The generic detector rejects connected components larger than 300 pixels.
    During a failed grasp the black Plug can merge with the gripper silhouette,
    so this detector first crops in metric 3-D around the last known Plug pose
    and then permits a large image component.  It consumes ordinary RGB-D only.
    """
    rgb = np.asarray(rgb, dtype=np.uint8)
    points = np.asarray(points, dtype=np.float32)
    reference = np.asarray(reference_xyz, dtype=np.float32).reshape(3)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or points.shape != rgb.shape:
        return None
    finite = np.all(np.isfinite(points), axis=-1)
    metric_distance = np.linalg.norm(points - reference, axis=-1)
    mask = (
        (rgb.max(axis=-1) < 90)
        & finite
        & (np.abs(points[..., 0]) <= 1.0)
        & (np.abs(points[..., 1]) <= 1.0)
        & (points[..., 2] >= 0.70)
        & (points[..., 2] <= 0.90)
        & (np.abs(points[..., 2] - reference[2]) <= 0.08)
        & (metric_distance <= 0.18)
    )
    height, width = mask.shape
    seen = np.zeros_like(mask)
    candidates: list[tuple[float, int, np.ndarray]] = []
    for seed_y, seed_x in zip(*np.nonzero(mask)):
        if seen[seed_y, seed_x]:
            continue
        component = [(int(seed_y), int(seed_x))]
        seen[seed_y, seed_x] = True
        for y, x in component:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if (
                        0 <= yy < height and 0 <= xx < width
                        and mask[yy, xx] and not seen[yy, xx]
                    ):
                        seen[yy, xx] = True
                        component.append((yy, xx))
        if len(component) < 3:
            continue
        values = np.stack([points[y, x] for y, x in component])
        center = np.median(values, axis=0).astype(np.float32)
        distance = float(np.linalg.norm(center - reference))
        if distance <= 0.15:
            candidates.append((distance, -len(component), center))
    if not candidates:
        return None
    return min(candidates, key=lambda value: (value[0], value[1]))[2].copy()


class PlugGlobalRegraspTrajectoryRoute(PlugCarryCorrectedTrajectoryRoute):
    """Use front RGB-D globally, then wrist RGB-D locally, after a missed grasp."""

    def configure_plug_carry_offset(self, path: Path | str) -> None:
        super().configure_plug_carry_offset(path)
        self.plug_tip_absence_count = 0
        self.plug_visual_regrasp_used = False
        self.plug_visual_regrasp_offsets: list[np.ndarray] = []
        self.plug_visual_regrasp_alignment_applied = False
        self.plug_visual_regrasp_probe_count = 0
        self.plug_global_regrasp_applied = False

    def reset(self) -> None:
        super().reset()
        self.plug_tip_absence_count = 0
        self.plug_visual_regrasp_used = False
        self.plug_visual_regrasp_offsets = []
        self.plug_visual_regrasp_alignment_applied = False
        self.plug_visual_regrasp_probe_count = 0
        self.plug_global_regrasp_applied = False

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
            measurement_kind = "silver_tip"
            candidate = None
            if tip is not None:
                rotation = quaternion_rotation_matrix_xyzw(
                    self.selected.ee_pose[alignment, 3:7]
                )
                desired_ee = tip - rotation @ reference
                candidate = desired_ee - self.selected.ee_pose[alignment, :3]
            elif self.plug_initial_center is not None and self.plug_grasp_offset is not None:
                body = dark_plug_near_reference_measurement(
                    wrist_rgb, wrist_points, self.plug_initial_center
                )
                if body is not None:
                    measurement_kind = "dark_body"
                    desired_ee = body + self.plug_grasp_offset
                    candidate = desired_ee - self.selected.ee_pose[alignment, :3]
                    candidate[2] = self.selected.translation_offset[2]
            if candidate is not None and np.all(np.isfinite(candidate)):
                self.plug_visual_regrasp_offsets.append(candidate.astype(np.float32))
                if self.plug_visual_regrasp_probe_count <= 3:
                    print(
                        "[eiwam-rlbench] plug visual regrasp observation "
                        f"kind={measurement_kind} cursor={self.cursor} "
                        f"candidate={candidate.tolist()}",
                        flush=True,
                    )
                if len(self.plug_visual_regrasp_offsets) >= 3:
                    proposed = np.median(
                        np.stack(self.plug_visual_regrasp_offsets[-5:]), axis=0
                    )
                    delta = proposed - self.selected.translation_offset
                    norm = float(np.linalg.norm(delta))
                    maximum_shift = 0.08 if measurement_kind == "dark_body" else 0.04
                    if norm <= maximum_shift:
                        self.selected = replace(
                            self.selected, translation_offset=proposed.astype(np.float32)
                        )
                        self.plug_visual_regrasp_alignment_applied = True
                        print(
                            "[eiwam-rlbench] wrist RGB-D visual plug regrasp alignment "
                            f"kind={measurement_kind} delta={delta.tolist()} "
                            f"offset={proposed.tolist()}",
                            flush=True,
                        )
                    elif self.plug_visual_regrasp_probe_count <= 5:
                        print(
                            "[eiwam-rlbench] wrist RGB-D visual plug regrasp rejected "
                            f"kind={measurement_kind} reason=shift_cap "
                            f"delta_norm={norm:.6f}",
                            flush=True,
                        )
            elif self.plug_visual_regrasp_probe_count in (1, 3, 6):
                print(
                    "[eiwam-rlbench] wrist RGB-D visual plug regrasp probe "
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
        global_center = None
        if (
            self.plug_initial_center is not None
            and front_rgb is not None and front_points is not None
        ):
            global_center = dark_plug_near_reference_measurement(
                front_rgb, front_points, self.plug_initial_center
            )
        if global_center is None and self.plug_initial_center is not None:
            global_center = dark_plug_near_reference_measurement(
                wrist_rgb, wrist_points, self.plug_initial_center
            )
        if global_center is not None and self.plug_grasp_offset is not None:
            alignment = self.selected.alignment_index
            desired_grasp = global_center + self.plug_grasp_offset
            candidate = desired_grasp - self.selected.ee_pose[alignment, :3]
            candidate[2] = self.selected.translation_offset[2]
            delta = candidate - self.selected.translation_offset
            if np.all(np.isfinite(candidate)) and float(np.linalg.norm(delta[:2])) <= 0.08:
                self.selected = replace(
                    self.selected, translation_offset=candidate.astype(np.float32)
                )
                self.plug_global_regrasp_applied = True
                print(
                    "[eiwam-rlbench] front RGB-D global plug regrasp alignment "
                    f"center={global_center.tolist()} delta={delta.tolist()} "
                    f"offset={candidate.tolist()}",
                    flush=True,
                )
            else:
                print(
                    "[eiwam-rlbench] front RGB-D global plug regrasp rejected "
                    f"reason=shift_cap delta={delta.tolist()}",
                    flush=True,
                )
        else:
            print(
                "[eiwam-rlbench] front RGB-D global plug regrasp rejected "
                "reason=no_tabletop_component",
                flush=True,
            )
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
