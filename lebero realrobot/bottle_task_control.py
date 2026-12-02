"""Pure feedback checks for staged bottle manipulation; never opens hardware."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def interpolate_holding_pose(actual: dict, commanded: dict, target: dict, alpha: float) -> dict:
    """Preserve unchanged servo targets under load; interpolate changed joints.

    A loaded joint's encoder position is not its holding command. Resetting the
    command to feedback on every other-joint operation causes incremental sag.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Invalid interpolation fraction")
    result = {}
    for side, joints in target.items():
        result[side] = {}
        for joint, destination in joints.items():
            previous, measured = commanded[side][joint], actual[side][joint]
            if not all(math.isfinite(v) for v in (previous, measured, destination)):
                raise ValueError("Nonfinite command/feedback")
            result[side][joint] = (previous if abs(destination-previous) < 1e-6
                                  else measured+alpha*(destination-measured))
    return result


class GripperHolds:
    """Retain commanded grip across motions of either arm, with bounded preload."""

    def __init__(self, preload: float = 1.5):
        if not math.isfinite(preload) or not 0 <= preload <= 2:
            raise ValueError("Invalid holding preload")
        self.preload = preload
        self.targets: dict[str, float] = {}
        self.compression_preloads: dict[str, float] = {}

    def latch_compression(self, side: str, requested: float, measured: float, preload: float) -> float:
        """Explicit soft-bottle mode, not a general increase for both grippers."""
        if side != "left" or not math.isfinite(preload) or not 1.5 <= preload <= 4:
            raise ValueError("Invalid bottle compression preload")
        if not all(math.isfinite(x) and 0 <= x <= 100 for x in (requested, measured)) or requested > measured:
            raise ValueError("Compression must be a valid closing target")
        self.compression_preloads[side] = preload
        return self.latch(side, requested, measured)

    def latch(self, side: str, requested: float, measured: float) -> float:
        if not all(math.isfinite(x) and 0 <= x <= 100 for x in (requested, measured)):
            raise ValueError("Invalid gripper feedback")
        if side in self.compression_preloads and requested > self.targets.get(side, measured) + 2:
            self.compression_preloads.pop(side)
        preload = self.compression_preloads.get(side, self.preload)
        target = max(measured - preload, min(measured + preload, requested))
        self.targets[side] = target
        return target

    def apply(self, pose: dict) -> dict:
        result = {side: dict(joints) for side, joints in pose.items()}
        for side, target in self.targets.items():
            if side in result:
                result[side]["gripper"] = target
        return result


@dataclass(frozen=True)
class GraspEvidence:
    frame_age_s: float
    contact: bool
    object_visible: bool
    tool_displacement_px: tuple[float, float]
    object_displacement_px: tuple[float, float]
    relative_drift_px: float
    lift_confirmed: bool
    sequence: int = -1
    captured_at: float = float("nan")


def grasp_verified(samples: list[GraspEvidence]) -> bool:
    """Contact alone cannot prove grasp: require fresh, visible co-motion + lift.

    lift_confirmed must come from independent wrist/depth geometry, not from
    commanding a lift or observing encoder stall. These fields are deliberately
    not fabricated from the existing 2D starting-scene detector.
    """
    if len(samples) < 3:
        return False
    recent = samples[-3:]
    if any(item.sequence < 0 or not math.isfinite(item.captured_at) for item in recent):
        return False
    if any(b.sequence <= a.sequence or not 0 < b.captured_at-a.captured_at <= .6 for a,b in zip(recent,recent[1:])):
        return False
    for item in recent:
        tool = np.asarray(item.tool_displacement_px, dtype=float)
        obj = np.asarray(item.object_displacement_px, dtype=float)
        values = [item.frame_age_s, item.relative_drift_px, *tool, *obj]
        if not np.isfinite(values).all():
            return False
        if not (0 <= item.frame_age_s <= .6 and item.contact and item.object_visible and item.lift_confirmed):
            return False
        if np.linalg.norm(tool) < 6 or np.linalg.norm(tool - obj) > 4 or not 0 <= item.relative_drift_px <= 4:
            return False
    return True


class BottleTaskGate:
    """Phase validation; external perception must supply measured evidence."""

    def __init__(self):
        self.phase = "bottle_grasp"
        self.failure: str | None = None

    def grasp(self, side: str, samples: list[GraspEvidence]) -> bool:
        expected = "left" if self.phase == "bottle_grasp" else "right" if self.phase == "cap_grasp" else None
        if side != expected or not grasp_verified(samples):
            return False
        self.phase = "cap_grasp" if side == "left" else "align_cap"
        return True

    def fitted(self, *, both_holds_verified: bool, wrist_fit_verified: bool, frame_age_s: float) -> bool:
        if (self.phase != "align_cap" or not both_holds_verified or not wrist_fit_verified
                or not math.isfinite(frame_age_s) or not 0 <= frame_age_s <= .6):
            return False
        self.phase = "place_bottle"
        return True

    def placed(self, *, bottle_supported: bool, cap_retained: bool, hands_clear: bool,
               frame_age_s: float) -> bool:
        if (self.phase != "place_bottle" or not bottle_supported or not cap_retained or not hands_clear
                or not math.isfinite(frame_age_s) or not 0 <= frame_age_s <= .6):
            return False
        self.phase = "complete"
        return True

    def fail(self, reason: str) -> None:
        self.phase, self.failure = "stopped", reason


def image_correction(error_px, jacobian, *, calibrated: bool, max_step: float = 1.0):
    """Bound a local image-servo correction; no guessed pixel-to-joint mapping."""
    if not calibrated:
        raise ValueError("A verified local image-to-joint calibration is required")
    matrix, error = np.asarray(jacobian, dtype=float), np.asarray(error_px, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 2 or matrix.shape[1] < 2 or error.shape != (2,):
        raise ValueError("Expected 2xN Jacobian and 2D image error")
    if not np.isfinite(matrix).all() or not np.isfinite(error).all() or not math.isfinite(max_step) or not 0 < max_step <= 2:
        raise ValueError("Invalid correction input")
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] < .05 or singular[0] / singular[-1] > 50:
        raise ValueError("Poorly conditioned calibration")
    correction = np.linalg.pinv(matrix) @ error
    return correction * min(1.0, max_step / max(float(np.max(np.abs(correction))), 1e-12))
