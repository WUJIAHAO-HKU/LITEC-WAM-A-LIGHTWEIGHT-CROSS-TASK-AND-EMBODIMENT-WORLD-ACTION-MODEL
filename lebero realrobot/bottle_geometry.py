"""Label-text-independent 2D observations for the purple-cap bottle setup.

This is a fixed-camera, object-specific geometric detector, not a metric pose
estimator. The colored sleeve and neck rim locate the bottle without matching
printed text. Transparent body boundaries and occluded rims remain uncertain.
It produces observations only; pixel coordinates must never become joint
commands without a separately validated image-to-robot calibration.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bottle_vision import read_bgr


@dataclass(frozen=True)
class Part:
    center: tuple[float, float]
    box: tuple[int, int, int, int]
    area: int


@dataclass(frozen=True)
class SceneGeometry:
    body: Part | None
    neck: Part | None
    cap: Part | None
    axis_deg: float | None
    mouth_hint: tuple[float, float] | None
    reasons: tuple[str, ...]

    @property
    def observed(self) -> bool:
        return self.body is not None and self.neck is not None and self.cap is not None and not self.reasons


def detect_scene(bgr: np.ndarray) -> SceneGeometry:
    base = _detect_scene(bgr, join_sleeve=False)
    if base.observed:
        return base
    joined = _detect_scene(bgr, join_sleeve=True)
    return joined if joined.observed else base


def _detect_scene(bgr: np.ndarray, *, join_sleeve: bool) -> SceneGeometry:
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image")
    height, width = bgr.shape[:2]
    # Work in the original calibrated image size; return native pixel units.
    image = cv2.resize(bgr, (640, 480))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([100, 45, 40]), np.array([155, 255, 255]))
    # Join sleeve fragments separated by black lettering; do not match text.
    # This detector is intentionally limited to a roughly horizontal bottle.
    if join_sleeve:
        mask = cv2.medianBlur(mask, 5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 7)))
    # Remove thin blue connections to nearby printed paper before shape tests.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    bodies, caps = [], []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        cx, cy = centers[i]
        if 355 <= cx <= 570 and 215 <= cy <= 390 and 1800 <= area <= 13000 and 40 <= w <= 170 and 38 <= h <= 140:
            bodies.append(i)
        if 150 <= cx <= 340 and 250 <= cy <= 440 and 300 <= area <= 2300 and 20 <= w <= 65 and 20 <= h <= 65:
            aspect, fill = w / h, area / (w * h)
            contour = max(cv2.findContours(np.uint8(labels == i) * 255, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * cv2.contourArea(contour) / max(perimeter ** 2, 1)
            if .7 <= aspect <= 1.4 and .35 <= fill <= .95 and circularity >= .65:
                caps.append(i)
    pairs = []
    for body in bodies:
        bx, by = centers[body]
        for neck in range(1, count):
            if neck == body:
                continue
            x, y, w, h, area = map(int, stats[neck])
            nx, ny = centers[neck]
            distance = float(np.linalg.norm(centers[neck] - centers[body]))
            if (nx > bx + 45 and abs(ny - by) < 70 and 55 <= distance <= 185
                    and 65 <= area <= min(2400, .65 * stats[body, 4])
                    and 8 <= w <= 75 and 15 <= h <= 85 and x + w < 637 and y + h < 470):
                pairs.append((body, neck))
    reasons = []
    if len(pairs) != 1:
        reasons.append("bottle_missing_or_ambiguous")
    if len(caps) != 1:
        reasons.append("cap_missing_or_ambiguous")

    def part(i):
        x, y, w, h, area = map(int, stats[i])
        return Part((float(centers[i, 0] * width / 640), float(centers[i, 1] * height / 480)),
                    (round(x * width / 640), round(y * height / 480), round(w * width / 640), round(h * height / 480)), area)

    body = neck = mouth = angle = None
    if len(pairs) == 1:
        bi, ni = pairs[0]
        body, neck = part(bi), part(ni)
        axis = centers[ni] - centers[bi]
        angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
        direction = axis / np.linalg.norm(axis)
        yy, xx = np.nonzero(labels == ni)
        pixels = np.column_stack((xx, yy))
        projections = pixels @ direction
        rim = pixels[projections >= np.percentile(projections, 88)]
        point = rim.mean(axis=0)
        mouth = (float(point[0] * width / 640), float(point[1] * height / 480))
    return SceneGeometry(body, neck, part(caps[0]) if len(caps) == 1 else None,
                         angle, mouth, tuple(reasons))


def compare_geometry(reference: SceneGeometry, current: SceneGeometry) -> dict:
    if not reference.observed or not current.observed:
        return {"status": "observation_unavailable", "reasons": current.reasons or reference.reasons}
    delta = {name: (np.asarray(getattr(current, name).center) - np.asarray(getattr(reference, name).center)).tolist()
             for name in ("body", "neck", "cap")}
    angle = (current.axis_deg - reference.axis_deg + 180) % 360 - 180
    return {"status": "observed_needs_calibrated_alignment", "offset_px": delta,
            "axis_offset_deg": angle, "metric_pose_available": False,
            "note": "Offsets are image measurements, not robot movement commands."}


def draw_geometry(image: np.ndarray, scene: SceneGeometry) -> np.ndarray:
    out = image.copy()
    for name, color in (("body", (60, 210, 60)), ("neck", (0, 180, 255)), ("cap", (255, 160, 20))):
        item = getattr(scene, name)
        if item is None:
            continue
        x, y, w, h = item.box
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.drawMarker(out, tuple(np.round(item.center).astype(int)), color, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(out, name, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    if scene.body and scene.neck:
        cv2.arrowedLine(out, tuple(np.round(scene.body.center).astype(int)), tuple(np.round(scene.neck.center).astype(int)), (0, 180, 255), 2)
    cv2.putText(out, "2D observation only - no metric pose", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 220), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--live", action="store_true", help="Read front camera only; never connect motors")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.json")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    live = None
    if args.live:
        from bimanual_recording import CameraWorker
        config = json.loads(args.config.read_text(encoding="utf-8"))
        profile = config.get("camera_profiles", {}).get("front", {})
        worker = CameraWorker(config["cameras"]["front"], profile.get("width", 640),
                              profile.get("height", 480), profile.get("fps", 15))
        worker.start()
        observations, sequences, ages = [], [], []
        deadline = time.monotonic() + 10
        try:
            while len(observations) < 5 and time.monotonic() < deadline:
                try:
                    sample = worker.snapshot()
                except RuntimeError:
                    time.sleep(.1)
                    continue
                age = time.monotonic() - sample.captured_monotonic
                if sample.sequence >= 30 and age <= .6 and (not sequences or sample.sequence > sequences[-1]):
                    current_image = sample.frame
                    observations.append(detect_scene(current_image))
                    sequences.append(sample.sequence)
                    ages.append(age)
                time.sleep(.15)
        finally:
            worker.stop()
        if len(observations) != 5:
            raise RuntimeError("Five distinct fresh camera frames were not available")
        visible = all(scene.observed for scene in observations)
        drift = {name: float(np.max(np.linalg.norm(
            np.asarray([getattr(scene, name).center for scene in observations])
            - np.asarray(getattr(observations[0], name).center), axis=1)))
                 for name in ("body", "neck", "cap")} if visible else {}
        live = {"camera_sequences": sequences, "max_frame_age_s": max(ages),
                "stable_2d_observation": visible and all(value < 4 for value in drift.values()),
                "drift_px": drift, "robot_connected": False}
    else:
        current_image = read_bgr(args.image)
    current, reference = detect_scene(current_image), detect_scene(read_bgr(args.reference))
    report = {"current": asdict(current), "reference": asdict(reference), "comparison": compare_geometry(reference, current)}
    if live is not None:
        report["live"] = live
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.live:
        raw_ok, raw_data = cv2.imencode(".png", current_image)
        if not raw_ok:
            raise RuntimeError("Could not encode raw live frame")
        args.output.with_suffix(".raw.png").write_bytes(raw_data.tobytes())
    ok, data = cv2.imencode(".jpg", draw_geometry(current_image, current))
    if not ok:
        raise RuntimeError("Could not encode diagnostic")
    args.output.write_bytes(data.tobytes())
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
