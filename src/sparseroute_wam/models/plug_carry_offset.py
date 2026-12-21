"""Train-only route-relative RGB-D carry correction for RLBench Plug."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from .rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    quaternion_rotation_matrix_xyzw,
)


_EPISODE_RE = re.compile(r"episode(\d+)\.npz$")


def silver_plug_tip_measurement(
    rgb: np.ndarray, points: np.ndarray, ee_xyz: np.ndarray
) -> np.ndarray | None:
    """Measure the carried silver plug tip in the wrist RGB-D frame."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    points = np.asarray(points, dtype=np.float32)
    ee = np.asarray(ee_xyz, dtype=np.float32).reshape(3)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or points.shape != rgb.shape:
        return None
    maximum = rgb.max(axis=-1).astype(np.int16)
    minimum = rgb.min(axis=-1).astype(np.int16)
    mask = (
        (maximum >= 70)
        & (maximum <= 230)
        & ((maximum - minimum) <= 30)
        & np.all(np.isfinite(points), axis=-1)
        & (points[..., 2] >= 0.60)
        & (points[..., 2] <= 1.20)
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
        if not 3 <= len(component) <= 500:
            continue
        ys = np.asarray([y for y, _ in component], dtype=np.float32)
        xs = np.asarray([x for _, x in component], dtype=np.float32)
        # The wrist camera is rigidly mounted: the carried pin is centered in
        # the upper half, while the two silver fingers remain near the bottom.
        if float(ys.mean()) > 0.55 * height:
            continue
        if not 0.15 * width <= float(xs.mean()) <= 0.85 * width:
            continue
        values = np.stack([points[y, x] for y, x in component])
        center = np.median(values, axis=0).astype(np.float32)
        distance = float(np.linalg.norm(center - ee))
        if 0.045 <= distance <= 0.12:
            candidates.append((abs(distance - 0.070), -len(component), center))
    if not candidates:
        return None
    return min(candidates, key=lambda value: (value[0], value[1]))[2].copy()


class PlugCarryOffsetReference:
    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as artifact:
            schema = str(np.asarray(artifact["schema"]).item())
            if schema != "sparseroute-wam.rlbench-plug-carry-offset.v2":
                raise ValueError("unsupported plug carry-offset artifact")
            if bool(np.asarray(artifact["official_validation_used"]).item()):
                raise ValueError("plug carry-offset artifact must not use official validation")
            if bool(np.asarray(artifact["sealed_test_used"]).item()):
                raise ValueError("plug carry-offset artifact must not use sealed test")
            indices = np.asarray(artifact["route_episode_indices"], np.int64)
            offsets = np.asarray(artifact["route_carry_local_offsets"], np.float32)
            samples = np.asarray(artifact["route_carry_samples"], np.int64)
            self.offsets = {
                int(index): offset.copy()
                for index, offset, count in zip(indices, offsets, samples)
                if int(count) > 0 and np.all(np.isfinite(offset))
            }
            self.axes = str(np.asarray(artifact["correction_axes"]).item())
            self.max_shift = float(np.asarray(artifact["max_runtime_shift_m"]).item())
        if self.axes not in {"xy", "xyz"}:
            raise ValueError("plug carry-offset axes must be xy or xyz")
        if not 0.0 < self.max_shift <= 0.10:
            raise ValueError("plug carry-offset maximum shift must be in (0, 0.10]")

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


class PlugCarryCorrectedTrajectoryRoute(RLBenchTrajectoryRoute):
    """Adds an opt-in endpoint correction; base behavior is identical when disabled."""

    def configure_plug_carry_offset(self, path: Path | str) -> None:
        self.plug_carry_offset_reference = PlugCarryOffsetReference(path)
        self.plug_carry_live_offsets: list[np.ndarray] = []
        self.plug_carry_endpoint_correction_applied = False

    def reset(self) -> None:
        super().reset()
        self.plug_carry_live_offsets = []
        self.plug_carry_endpoint_correction_applied = False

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
            wrist_rgb, wrist_points, current_pose, front_rgb, front_points, current_gripper
        )
        if recovered:
            self.plug_carry_live_offsets = []
            self.plug_carry_endpoint_correction_applied = False
            return True
        reference_model = getattr(self, "plug_carry_offset_reference", None)
        if (
            reference_model is None
            or self.selected_task != "plug_charger_in_power_supply"
            or self.selected is None
            or self.plug_carry_endpoint_correction_applied
            or wrist_points is None
            or current_gripper is None
            or float(current_gripper) >= 0.5
            or not self.grasp_dwell_complete
        ):
            return False
        reference = reference_model.for_path(self.selected.path)
        if reference is None:
            return False
        release = np.flatnonzero(
            (self.selected.gripper[:-1] < 0.5) & (self.selected.gripper[1:] >= 0.5)
        )
        release_index = int(release[0]) if release.size else len(self.selected.ee_pose) - 1
        if not self.selected.alignment_index + 4 <= self.cursor <= release_index - 4:
            return False
        pose = np.asarray(current_pose, np.float32).reshape(-1)
        if pose.size < 7 or not np.all(np.isfinite(pose[:7])):
            return False
        center = silver_plug_tip_measurement(wrist_rgb, wrist_points, pose[:3])
        if center is None:
            return False
        rotation = quaternion_rotation_matrix_xyzw(pose[3:7])
        local = rotation.T @ np.asarray(center - pose[:3], np.float32)
        self.plug_carry_live_offsets.append(local.astype(np.float32))
        if len(self.plug_carry_live_offsets) < 3:
            return False
        live = np.median(np.stack(self.plug_carry_live_offsets), axis=0)
        release_rotation = quaternion_rotation_matrix_xyzw(
            self.selected.ee_pose[release_index, 3:7]
        )
        correction = reference_model.bound(release_rotation @ (reference - live))
        self.selected = replace(
            self.selected,
            final_translation_offset=(
                self.selected.final_translation_offset + correction
            ).astype(np.float32),
        )
        self.plug_carry_endpoint_correction_applied = True
        print(
            "[eiwam-rlbench] train-route-relative plug carry endpoint correction "
            f"route_reference={reference.tolist()} live={live.tolist()} "
            f"correction={correction.tolist()}",
            flush=True,
        )
        return False
