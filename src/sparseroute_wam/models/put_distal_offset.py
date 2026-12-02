"""Train-only route-relative RGB-D distal correction for RLBench PutUmbrella."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    quaternion_rotation_matrix_xyzw,
    umbrella_wrist_carry_distal_measurement,
)


_EPISODE_RE = re.compile(r"episode(\d+)\.npz$")


class PutDistalOffsetReference:
    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as artifact:
            schema = str(np.asarray(artifact["schema"]).item())
            if schema != "sparseroute-wam.rlbench-put-distal-offset.v1":
                raise ValueError("unsupported put distal-offset artifact")
            if bool(np.asarray(artifact["official_validation_used"]).item()):
                raise ValueError("put distal-offset artifact must not use official validation")
            if bool(np.asarray(artifact["sealed_test_used"]).item()):
                raise ValueError("put distal-offset artifact must not use sealed test")
            indices = np.asarray(artifact["route_episode_indices"], np.int64)
            offsets = np.asarray(artifact["route_distal_local_offsets"], np.float32)
            counts = np.asarray(artifact["route_sample_counts"], np.int64)
            self.offsets = {
                int(index): offset.copy()
                for index, offset, count in zip(indices, offsets, counts)
                if int(count) > 0 and np.all(np.isfinite(offset))
            }
            self.axes = str(np.asarray(artifact["correction_axes"]).item())
            self.max_shift = float(np.asarray(artifact["max_runtime_shift_m"]).item())
        if self.axes not in {"xy", "xyz"}:
            raise ValueError("put distal-offset axes must be xy or xyz")
        if not 0.0 < self.max_shift <= 0.10:
            raise ValueError("put distal-offset maximum shift must be in (0, 0.10]")

    def for_path(self, path: Path) -> np.ndarray | None:
        match = _EPISODE_RE.search(Path(path).name)
        if match is None:
            return None
        value = self.offsets.get(int(match.group(1)))
        return None if value is None else value.copy()

    def bound(self, delta: np.ndarray) -> np.ndarray:
        value = np.asarray(delta, np.float32).copy()
        if self.axes == "xy":
            value[2] = 0.0
        norm = float(np.linalg.norm(value))
        if norm > self.max_shift:
            value *= self.max_shift / max(norm, 1e-8)
        return value


class PutDistalCorrectedTrajectoryRoute(RLBenchTrajectoryRoute):
    """Adds an opt-in carried-object correction; disabled behavior is unchanged."""

    def configure_put_distal_offset(self, path: Path | str) -> None:
        self.put_distal_offset_reference = PutDistalOffsetReference(path)
        self.put_distal_endpoint_correction_applied = False

    def reset(self) -> None:
        super().reset()
        self.put_distal_endpoint_correction_applied = False

    def _observe_put_wrist_carry(
        self,
        pose: np.ndarray,
        current_gripper: float,
        wrist_rgb: np.ndarray | None,
        wrist_points: np.ndarray | None,
    ) -> None:
        super()._observe_put_wrist_carry(
            pose, current_gripper, wrist_rgb, wrist_points
        )
        reference_model = getattr(self, "put_distal_offset_reference", None)
        if (
            reference_model is None
            or self.selected_task != "put_umbrella_in_umbrella_stand"
            or self.selected is None
            or self.put_distal_endpoint_correction_applied
            or float(current_gripper) >= 0.5
            or wrist_rgb is None
            or wrist_points is None
        ):
            return
        reference = reference_model.for_path(self.selected.path)
        if reference is None:
            return
        release = np.flatnonzero(
            (self.selected.gripper[:-1] < 0.5) & (self.selected.gripper[1:] >= 0.5)
        )
        if not release.size:
            return
        release_index = int(release[0])
        if not self.selected.alignment_index + 5 <= self.cursor <= release_index - 6:
            return
        pose = np.asarray(pose, np.float32).reshape(-1)
        if pose.size < 7 or not np.all(np.isfinite(pose[:7])):
            return
        distal = umbrella_wrist_carry_distal_measurement(
            wrist_rgb, wrist_points, pose[:3]
        )
        if distal is None:
            return
        current_rotation = quaternion_rotation_matrix_xyzw(pose[3:7])
        live_local = current_rotation.T @ (distal - pose[:3])
        if not np.all(np.isfinite(live_local)) or not 0.055 <= float(np.linalg.norm(live_local)) <= 0.40:
            return
        endpoint_rotation = quaternion_rotation_matrix_xyzw(
            self._orientation_for_index(release_index)
        )
        correction = reference_model.bound(
            endpoint_rotation @ (reference - live_local)
        )
        self.selected = replace(
            self.selected,
            final_translation_offset=(
                self.selected.final_translation_offset + correction
            ).astype(np.float32),
        )
        self.put_distal_endpoint_correction_applied = True
        print(
            "[eiwam-rlbench] train-route-relative put distal endpoint correction "
            f"route_reference={reference.tolist()} live={live_local.tolist()} "
            f"correction={correction.tolist()}",
            flush=True,
        )
