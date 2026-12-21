"""Visual bottle localization and reachable-workspace checks for the fixed front camera.

The detector localizes the demonstrated bottle label with local image features,
so it remains usable after moderate translation and in-plane rotation.  It does
not emit robot commands.  Control code must reject low-confidence or clipped
detections before attempting a grasp.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BottleDetection:
    center_x: float
    center_y: float
    angle_deg: float
    width: float
    height: float
    inlier_count: int
    match_count: int
    confidence: float
    clipped: bool
    reachable: bool
    reference_dx: float
    reference_dy: float
    task_ready: bool


def read_bgr(path: Path) -> np.ndarray:
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def _feature_engine() -> tuple[cv2.Feature2D, int]:
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.025), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=1800, fastThreshold=8), cv2.NORM_HAMMING


def detect_bottle(
    reference: np.ndarray,
    scene: np.ndarray,
    *,
    reference_roi: tuple[float, float, float, float] = (0.625, 0.455, 0.955, 0.765),
    minimum_matches: int = 10,
) -> tuple[BottleDetection | None, np.ndarray | None]:
    """Locate the bottle from a reference frame and return its scene quadrilateral."""

    if reference.ndim != 3 or scene.ndim != 3:
        raise ValueError("reference and scene must be BGR images")
    rh, rw = reference.shape[:2]
    x0, y0, x1, y1 = reference_roi
    left, top = int(round(x0 * rw)), int(round(y0 * rh))
    right, bottom = int(round(x1 * rw)), int(round(y1 * rh))
    template = reference[top:bottom, left:right]
    if template.size == 0:
        raise ValueError("empty reference ROI")

    engine, norm = _feature_engine()
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    key_t, desc_t = engine.detectAndCompute(template_gray, None)
    key_s, desc_s = engine.detectAndCompute(scene_gray, None)
    if desc_t is None or desc_s is None:
        return None, None
    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(desc_t, desc_s, k=2)
    ratio = 0.72 if norm == cv2.NORM_L2 else 0.78
    good = [first for first, second in pairs if first.distance < ratio * second.distance]
    if len(good) < minimum_matches:
        return None, None

    source = np.float32([key_t[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    target = np.float32([key_s[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if homography is None or mask is None:
        return None, None
    inliers = int(mask.ravel().sum())
    if inliers < max(7, minimum_matches // 2):
        return None, None

    th, tw = template.shape[:2]
    corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
    polygon = cv2.perspectiveTransform(corners, homography).reshape(4, 2)
    if not np.isfinite(polygon).all():
        return None, None
    center = polygon.mean(axis=0)
    top_edge = polygon[1] - polygon[0]
    side_edge = polygon[3] - polygon[0]
    width = float(np.linalg.norm(top_edge))
    height = float(np.linalg.norm(side_edge))
    angle = float(np.degrees(np.arctan2(top_edge[1], top_edge[0])))
    sh, sw = scene.shape[:2]
    margin = 4.0
    clipped = bool(
        np.any(polygon[:, 0] < margin)
        or np.any(polygon[:, 0] > sw - margin)
        or np.any(polygon[:, 1] < margin)
        or np.any(polygon[:, 1] > sh - margin)
    )
    # Empirical front-camera envelope from successful bottle demonstrations.
    # The lower boundary prevents repeating a grasp against the calibrated
    # shoulder-extension limit when the bottle has rolled toward the operator.
    reachable = bool(0.56 * sw <= center[0] <= 0.94 * sw and 0.43 * sh <= center[1] <= 0.78 * sh)
    confidence = float(np.clip((inliers / max(len(good), 1)) * min(1.0, inliers / 22.0), 0.0, 1.0))
    reference_center = np.asarray([(left + right) / 2.0, (top + bottom) / 2.0], dtype=np.float32)
    reference_dx = float(center[0] - reference_center[0])
    reference_dy = float(center[1] - reference_center[1])
    wrapped_angle = float((angle + 180.0) % 360.0 - 180.0)
    reference_width = float(right - left)
    reference_height = float(bottom - top)
    scale_ok = 0.78 <= width / reference_width <= 1.28 and 0.78 <= height / reference_height <= 1.28
    task_ready = bool(
        reachable
        and not clipped
        and confidence >= 0.35
        and abs(reference_dx) <= 24.0
        and abs(reference_dy) <= 20.0
        and abs(wrapped_angle) <= 12.0
        and scale_ok
    )
    return (
        BottleDetection(
            center_x=float(center[0]),
            center_y=float(center[1]),
            angle_deg=angle,
            width=width,
            height=height,
            inlier_count=inliers,
            match_count=len(good),
            confidence=confidence,
            clipped=clipped,
            reachable=reachable and not clipped and confidence >= 0.35,
            reference_dx=reference_dx,
            reference_dy=reference_dy,
            task_ready=task_ready,
        ),
        polygon,
    )


def render_detection(scene: np.ndarray, detection: BottleDetection | None, polygon: np.ndarray | None) -> np.ndarray:
    output = scene.copy()
    if detection is None or polygon is None:
        cv2.putText(output, "BOTTLE NOT LOCALIZED", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return output
    color = (40, 190, 40) if detection.task_ready else ((0, 180, 255) if detection.reachable else (0, 90, 255))
    cv2.polylines(output, [np.int32(np.round(polygon))], True, color, 3, cv2.LINE_AA)
    center = (int(round(detection.center_x)), int(round(detection.center_y)))
    cv2.drawMarker(output, center, color, cv2.MARKER_CROSS, 22, 2)
    label = (
        f"center=({detection.center_x:.0f},{detection.center_y:.0f}) "
        f"angle={detection.angle_deg:.1f} conf={detection.confidence:.2f} "
        f"{'TASK READY' if detection.task_ready else ('REACHABLE; ALIGN' if detection.reachable else 'REPOSITION REQUIRED')}"
    )
    cv2.putText(output, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = read_bgr(args.reference)
    scene = read_bgr(args.image)
    detection, polygon = detect_bottle(reference, scene)
    rendered = render_detection(scene, detection, polygon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("Could not encode output")
    args.output.write_bytes(encoded.tobytes())
    report = None if detection is None else asdict(detection)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
