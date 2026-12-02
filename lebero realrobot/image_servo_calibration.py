"""Fit and validate a LOCAL image Jacobian from measured synchronized samples.

Coordinates are pixels and LeRobot normalized joint units, not degrees or mm.
The fitter never opens cameras/serial ports and never marks synthetic data as
hardware calibration. No calibration is inferred from a single replay trace.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from bottle_task_control import image_correction

ARM_JOINTS = {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"}


@dataclass(frozen=True)
class LocalCalibration:
    camera_id: str
    camera_session: str
    side: str
    joint_names: tuple[str, ...]
    image_size: tuple[int, int]
    center_q: tuple[float, ...]
    radius: float
    fixed_q: dict[str, float]
    jacobian: tuple[tuple[float, ...], ...]
    validation_rmse_px: float
    validation_max_error_px: float
    verified: bool
    reasons: tuple[str, ...]

    def correction(self, *, error_px, q, fixed_q, camera_id, camera_session, side, image_size, frame_age_s):
        if not self.verified:
            raise ValueError(f"Calibration rejected: {self.reasons}")
        if (camera_id != self.camera_id or camera_session != self.camera_session
                or side != self.side or tuple(image_size) != self.image_size):
            raise ValueError("Camera/session/arm/image size does not match calibration")
        q = np.asarray(q, dtype=float)
        error = np.asarray(error_px, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError("Invalid measured joints")
        if set(fixed_q) != set(self.fixed_q) or any(not np.isfinite(fixed_q[name]) or abs(fixed_q[name]-value) > .3 for name,value in self.fixed_q.items()):
            raise ValueError("Other arm joints changed since calibration")
        if not np.isfinite(frame_age_s) or not 0 <= frame_age_s <= .6:
            raise ValueError("Stale observation")
        if np.max(np.abs(q - self.center_q)) > self.radius:
            raise ValueError("Outside local calibration neighborhood")
        if error.shape != (2,) or not np.isfinite(error).all() or np.linalg.norm(error) > 20:
            raise ValueError("Target outside this local correction range")
        step = image_correction(error, self.jacobian, calibrated=True, max_step=.75)
        if np.max(np.abs(q + step - self.center_q)) > self.radius:
            raise ValueError("Correction would leave calibrated neighborhood")
        return step


def fit_calibration(data: dict) -> LocalCalibration:
    names = tuple(data["joint_names"])
    if len(names) != 2 or len(set(names)) != 2 or not set(names) <= ARM_JOINTS:
        raise ValueError("Two independent non-gripper joints are required")
    if data.get("joint_units") != "lerobot_normalized":
        raise ValueError("Joint units must explicitly be lerobot_normalized")
    if not data.get("camera_id") or not data.get("camera_session") or data["side"] not in ("left", "right"):
        raise ValueError("Missing camera identity/session or invalid side")
    size = tuple(data["image_size"])
    if len(size) != 2 or any(not isinstance(v, int) or v <= 0 for v in size):
        raise ValueError("Invalid image size")
    center = np.asarray(data["center_q"], dtype=float)
    radius = float(data.get("radius", 2.0))
    if center.shape != (2,) or not np.isfinite(center).all() or not 0 < radius <= 3:
        raise ValueError("Invalid calibration neighborhood")
    fixed_q = data.get("fixed_q", {})
    if set(fixed_q) != ARM_JOINTS-set(names) or any(not np.isfinite(v) or not -100 <= v <= 100 for v in fixed_q.values()):
        raise ValueError("Remaining arm joints must have explicit fixed positions")
    sets = {}
    all_sequences = set()
    groups = {}
    for split in ("train", "validation"):
        rows = data[split]
        if len(rows) < (8 if split == "train" else 4):
            raise ValueError("Insufficient independent calibration samples")
        q, uv, row_groups = [], [], set()
        for row in rows:
            sequence = row["sequence"]
            if sequence in all_sequences:
                raise ValueError("Duplicate camera frame across calibration samples")
            all_sequences.add(sequence)
            camera_t, joint_t = float(row["camera_time"]), float(row["joint_time"])
            if not np.isfinite([camera_t,joint_t]).all() or abs(camera_t-joint_t) > .12:
                raise ValueError("Unsynchronized image and joint feedback")
            if not row.get("settled"):
                raise ValueError("Calibration samples must be settled measurements")
            fixed_actual = row.get("fixed_q_actual", {})
            if set(fixed_actual) != set(fixed_q) or any(not np.isfinite(fixed_actual[name]) or abs(fixed_actual[name]-value) > .3 for name,value in fixed_q.items()):
                raise ValueError("Non-calibrated joints moved during sampling")
            q.append(row["q_actual"])
            uv.append(row["uv"])
            row_groups.add(str(row["perturbation_id"]))
        q, uv = np.asarray(q,dtype=float), np.asarray(uv,dtype=float)
        if q.shape != (len(rows),2) or uv.shape != (len(rows),2) or not np.isfinite(q).all() or not np.isfinite(uv).all():
            raise ValueError("Invalid calibration arrays")
        if np.max(np.abs(q-center)) > radius:
            raise ValueError("Samples extend beyond the local calibration neighborhood")
        if (uv < 0).any() or (uv[:,0] >= size[0]).any() or (uv[:,1] >= size[1]).any():
            raise ValueError("Image observations lie outside the frame")
        sets[split], groups[split] = (q, uv), row_groups
    if groups["train"] & groups["validation"]:
        raise ValueError("Validation perturbations overlap training perturbations")
    reasons = []
    q, uv = sets["train"]
    design = np.column_stack((q-center, np.ones(len(q))))
    if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 50 or np.any(np.ptp(q,axis=0)<.5):
        raise ValueError("Calibration motions do not independently excite both joints")
    coefficients, *_ = np.linalg.lstsq(design, uv, rcond=None)
    matrix = coefficients[:2].T
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] < .05 or singular[0]/singular[-1] > 50:
        reasons.append("poorly_conditioned_image_jacobian")
    vq, vuv = sets["validation"]
    if np.linalg.matrix_rank(np.column_stack((vq-center,np.ones(len(vq))))) < 3 or np.any(np.ptp(vq,axis=0) < .4):
        raise ValueError("Validation must independently vary both joints")
    errors = np.linalg.norm(np.column_stack((vq-center,np.ones(len(vq)))) @ coefficients - vuv, axis=1)
    rmse, maximum = float(np.sqrt(np.mean(errors**2))), float(np.max(errors))
    if rmse > 1.5 or maximum > 3:
        reasons.append("held_out_prediction_error")
    if data.get("provenance") != "hardware_measured":
        reasons.append("not_hardware_measured")
    return LocalCalibration(data["camera_id"],data["camera_session"],data["side"],names,size,
                            tuple(center),radius,dict(fixed_q),tuple(tuple(row) for row in matrix),
                            rmse,maximum,not reasons,tuple(reasons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = fit_calibration(json.loads(args.samples.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(asdict(result),indent=2),encoding="utf-8")
    print(json.dumps(asdict(result)))
    if not result.verified:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
