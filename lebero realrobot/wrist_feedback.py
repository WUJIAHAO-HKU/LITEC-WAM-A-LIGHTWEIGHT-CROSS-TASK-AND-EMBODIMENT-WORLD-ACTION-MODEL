"""Track a selected object patch within one wrist-camera sequence.

Short-term optical flow, not demonstration image matching. Relative stability
and background motion are only holding evidence, never proof of lift or fit.
There is no motor access in this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from bottle_vision import read_bgr


@dataclass(frozen=True)
class WristEvidence:
    sequence: int
    visible: bool
    reason: str
    object_drift_px: float = 0.0
    background_motion_px: float = 0.0
    tracked_object_points: int = 0
    holding_candidate: bool = False
    lift_confirmed: bool = False
    fit_confirmed: bool = False


class WristTracker:
    def __init__(self, image, roi, sequence: int, captured_at: float):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x, y, w, h = map(int, roi)
        height, width = gray.shape
        if x < 0 or y < 0 or w < 16 or h < 16 or x + w > width or y + h > height:
            raise ValueError("Object ROI is outside the image or too small")
        if not np.isfinite(captured_at) or sequence < 0:
            raise ValueError("Invalid initial frame identity")
        object_mask = np.zeros_like(gray)
        object_mask[y:y+h, x:x+w] = 255
        background_mask = np.full_like(gray, 255)
        background_mask[max(0,y-25):min(height,y+h+25), max(0,x-25):min(width,x+w+25)] = 0
        # Lower part of a wrist image contains fingers fixed to the camera.
        background_mask[int(.65 * height):] = 0
        self.obj = self._points(gray, object_mask)
        self.bg = self._points(gray, background_mask)
        if len(self.obj) < 12 or len(self.bg) < 12:
            raise ValueError("Insufficient object/background texture for tracking")
        self.initial_object_count = len(self.obj)
        self.gray, self.sequence, self.captured_at = gray, sequence, captured_at
        self.obj_total = np.zeros(2)
        self.bg_total = np.zeros(2)
        self.frames = 0
        self.lost = False

    @staticmethod
    def _points(gray, mask):
        points = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=.02, minDistance=5, mask=mask)
        return np.empty((0,1,2), dtype=np.float32) if points is None else points

    def _flow(self, points, gray):
        if len(points) < 8:
            return points[:0], np.zeros(2)
        new, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, None, winSize=(21,21), maxLevel=3)
        if new is None:
            return points[:0], np.zeros(2)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, winSize=(21,21), maxLevel=3)
        if back is None:
            return points[:0], np.zeros(2)
        ok = (status.ravel() != 0) & (reverse.ravel() != 0)
        ok &= np.linalg.norm(back[:,0] - points[:,0], axis=1) < 1.0
        height, width = gray.shape
        ok &= (new[:,0,0] >= 0) & (new[:,0,0] < width) & (new[:,0,1] >= 0) & (new[:,0,1] < height)
        old, new = points[ok], new[ok]
        if len(new) < 8:
            return new[:0], np.zeros(2)
        _, inliers = cv2.estimateAffinePartial2D(old[:,0], new[:,0], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if inliers is None:
            return new[:0], np.zeros(2)
        keep = inliers.ravel().astype(bool)
        return new[keep], np.median(new[keep,0] - old[keep,0], axis=0)

    def update(self, image, sequence: int, captured_at: float, now: float) -> WristEvidence:
        if self.lost:
            return WristEvidence(sequence, False, "tracking_lost_reinitialize_required")
        if not np.isfinite([captured_at, now]).all() or not 0 <= now - captured_at <= .6:
            self.lost = True
            return WristEvidence(sequence, False, "stale_frame")
        if sequence <= self.sequence or captured_at <= self.captured_at:
            return WristEvidence(sequence, False, "duplicate_or_reordered_frame")
        if captured_at - self.captured_at > .6:
            self.lost = True
            return WristEvidence(sequence, False, "tracking_gap")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.gray.shape:
            self.lost = True
            return WristEvidence(sequence, False, "image_size_changed")
        obj, obj_delta = self._flow(self.obj, gray)
        bg, bg_delta = self._flow(self.bg, gray)
        if len(obj) < max(10, self.initial_object_count * .3) or len(bg) < 8:
            self.lost = True
            return WristEvidence(sequence, False, "insufficient_tracking_support", tracked_object_points=len(obj))
        self.obj_total += obj_delta
        self.bg_total += bg_delta
        self.obj, self.bg, self.gray = obj, bg, gray
        self.sequence, self.captured_at = sequence, captured_at
        self.frames += 1
        drift, background = float(np.linalg.norm(self.obj_total)), float(np.linalg.norm(self.bg_total))
        candidate = self.frames >= 3 and drift <= 4 and background >= 8
        return WristEvidence(sequence, True, "holding_candidate" if candidate else "observing",
                             drift, background, len(obj), candidate)


class WristMonitor:
    """Continuously observe an existing camera worker, including command pauses.

    Does not open a second capture handle and does not issue any robot commands.
    A LOST state stays latched until explicit reinitialization on a visible ROI.
    """
    def __init__(self, camera_worker, roi):
        sample = camera_worker.snapshot()
        if not 0 <= time.monotonic()-sample.captured_monotonic <= .6:
            raise ValueError("Cannot initialize from a stale wrist frame")
        self.worker = camera_worker
        self.tracker = WristTracker(sample.frame,roi,sample.sequence,sample.captured_monotonic)
        self._last = WristEvidence(sample.sequence,True,"initialized")
        self._updated_at = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run,daemon=True,name="wrist-object-monitor")

    def start(self):
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                sample = self.worker.snapshot()
                if sample.sequence == self.tracker.sequence and now-sample.captured_monotonic <= .6:
                    self._stop.wait(.03)
                    continue
                result = self.tracker.update(sample.frame,sample.sequence,sample.captured_monotonic,now)
            except Exception as exc:
                self.tracker.lost = True
                result = WristEvidence(-1,False,f"camera_error: {exc}")
            with self._lock:
                self._last,self._updated_at = result,now
            self._stop.wait(.03)

    def snapshot(self):
        with self._lock:
            result = asdict(self._last)
            result["observation_age_s"] = time.monotonic()-self._updated_at
        if result["observation_age_s"] > .6:
            result.update(visible=False,holding_candidate=False,reason="monitor_not_updating")
        return result

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--stream", default="right_wrist")
    parser.add_argument("--physical-side", choices=["left", "right"], required=True)
    parser.add_argument("--start", type=int, default=105)
    parser.add_argument("--end", type=int, default=155)
    parser.add_argument("--roi", type=int, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = [json.loads(line) for line in (args.recording / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    if not 0 <= args.start < args.end < len(samples):
        raise ValueError("Invalid frame range")
    tracker, results = None, []
    for sample in samples[args.start:args.end+1]:
        if args.stream not in sample.get("images", {}):
            results.append({"frame": sample["frame_index"], "reason": "missing_image"})
            tracker = None
            continue
        camera = sample["camera"][args.stream]
        image = read_bgr(args.recording / sample["images"][args.stream])
        if tracker is None:
            tracker = WristTracker(image, args.roi, camera["sequence"], camera["captured_monotonic"])
            continue
        # Offline playback clock follows frame delivery. The original writer
        # sometimes sampled motors just before the camera thread delivered a
        # newer frame; preserve that skew instead of passing negative age.
        camera_time = camera["captured_monotonic"]
        sample_time = sample["sampled_monotonic"]
        evidence = tracker.update(image, camera["sequence"], camera_time, max(camera_time, sample_time))
        results.append({"frame": sample["frame_index"], "motor_camera_skew_s": sample_time-camera_time,
                        **asdict(evidence)})
    report = {"stream_directory": args.stream, "physical_side_annotation": args.physical_side,
              "holding_candidate_frames": sum(row.get("holding_candidate", False) for row in results),
              "lift_or_fit_verified": False, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}))


if __name__ == "__main__":
    main()
