"""Bimanual SO-101 recording, replay, camera and storage primitives.

The module deliberately contains no pygame dependency.  The GUI imports this
module, while unit tests exercise trajectory persistence without robot
hardware.  Motor access is lazy so that the data format can be inspected on a
machine without LeRobot installed.
"""

from __future__ import annotations

import json
import math
import queue
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contact_aware_gripper import (
    ContactAwareGripper,
    configure_haptic,
    engage_haptic,
    release_haptic,
    restore_haptic_limit,
)
from safe_relative_joint import JOINTS, assert_unchanged_ports, check_bus, clamp
from direct_goal_execution import write_bimanual_goals


SIDES = ("left", "right")
CAMERA_ROLES = ("front", "left_wrist", "right_wrist")
RAW_CALIBRATION_TOLERANCE = 8


def utc_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def safe_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value.strip())
    cleaned = cleaned.strip("_-")[:64]
    return cleaned or datetime.now().strftime("trajectory_%Y%m%d_%H%M%S")


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def pose_distance(first: dict[str, dict[str, float]], second: dict[str, dict[str, float]]) -> float:
    return max(abs(float(first[side][joint]) - float(second[side][joint])) for side in SIDES for joint in JOINTS)


def validate_pose(pose: dict[str, Any]) -> dict[str, dict[str, float]]:
    if set(pose) != set(SIDES):
        raise ValueError(f"Pose sides must be {SIDES}, got {sorted(pose)}")
    result: dict[str, dict[str, float]] = {}
    for side in SIDES:
        if set(pose[side]) != set(JOINTS):
            raise ValueError(f"Incomplete pose for {side}")
        result[side] = {}
        for joint in JOINTS:
            value = float(pose[side][joint])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite pose value for {side}/{joint}")
            low, high = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
            if not low <= value <= high:
                raise ValueError(f"Pose value outside normalized range for {side}/{joint}: {value}")
            result[side][joint] = value
    return result


@dataclass
class CameraFrame:
    frame: np.ndarray
    captured_monotonic: float
    sequence: int
    focus_score: float | None = None


class CameraWorker:
    def __init__(
        self,
        index: int,
        width: int,
        height: int,
        fps: int,
        *,
        fourcc: str = "MJPG",
        focus_check_interval: int = 15,
        backend: int | None = None,
        reconnect: bool = True,
        history_size: int = 0,
    ) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = str(fourcc).upper()
        self.focus_check_interval = max(1, int(focus_check_interval))
        self.backend = backend
        self.reconnect = bool(reconnect)
        if not 0 <= history_size <= 128:
            raise ValueError('Camera history_size must be 0--128')
        self._history = deque(maxlen=history_size)
        self._lock = threading.Lock()
        self._frame: CameraFrame | None = None
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.index}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # UVC devices on Windows are not consistent about which OpenCV
        # backend accepts a numeric index.  Cycle through the available
        # backends instead of retrying a permanently unavailable DSHOW path.
        backends = []
        for candidate in (
            getattr(cv2, "CAP_DSHOW", None),
            getattr(cv2, "CAP_MSMF", None),
            cv2.CAP_ANY,
        ):
            if candidate is not None and candidate not in backends:
                backends.append(candidate)
        if self.backend is not None:
            backends = [self.backend]
        sequence = 0
        focus_score: float | None = None
        backend_cursor = 0
        while not self._stop.is_set():
            backend = backends[backend_cursor % len(backends)]
            backend_cursor += 1
            capture = cv2.VideoCapture(self.index, backend)
            try:
                if len(self.fourcc) == 4:
                    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                capture.set(cv2.CAP_PROP_FPS, self.fps)
                if not capture.isOpened():
                    raise RuntimeError(f"Camera index {self.index} could not open; retrying")
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Camera index {self.index} stopped returning frames; retrying")
                    sequence += 1
                    if sequence == 1 or sequence % self.focus_check_interval == 0:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        focus_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    sample = CameraFrame(
                        frame=frame,
                        captured_monotonic=time.monotonic(),
                        sequence=sequence,
                        focus_score=focus_score,
                    )
                    with self._lock:
                        self._frame = sample
                        self._history.append(sample)
                        self._error = None
            except Exception as exc:  # camera thread reports the error to the UI loop
                with self._lock:
                    self._error = str(exc)
            finally:
                capture.release()
            if not self.reconnect:
                return
            if not self._stop.wait(1.0):
                continue

    def snapshot(self) -> CameraFrame:
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            if self._frame is None:
                raise RuntimeError(f"Camera index {self.index} has no frame yet")
            return CameraFrame(
                self._frame.frame.copy(),
                self._frame.captured_monotonic,
                self._frame.sequence,
                self._frame.focus_score,
            )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def history_since(self, sequence: int, *, not_before: float, not_after: float) -> list[CameraFrame]:
        """Copy actual captured receipts, never invent or refresh timestamps."""
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            if not self._history.maxlen:
                raise RuntimeError('Camera history was not enabled')
            return [CameraFrame(x.frame.copy(), x.captured_monotonic, x.sequence, x.focus_score)
                    for x in self._history if x.sequence > sequence
                    and not_before <= x.captured_monotonic <= not_after]


class CameraHub:
    def __init__(
        self,
        mapping: dict[str, int],
        width: int,
        height: int,
        fps: int,
        profiles: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if set(mapping) != set(CAMERA_ROLES) or len(set(mapping.values())) != 3:
            raise ValueError("Three distinct camera indices are required")
        self.mapping = {role: int(mapping[role]) for role in CAMERA_ROLES}
        profiles = profiles or {}
        self.minimum_focus_scores = {
            role: float(profiles.get(role, {}).get("min_focus_score", 0.0)) for role in CAMERA_ROLES
        }
        self.workers = {}
        for role, index in self.mapping.items():
            profile = profiles.get(role, {})
            self.workers[index] = CameraWorker(
                index,
                int(profile.get("width", width)),
                int(profile.get("height", height)),
                int(profile.get("fps", fps)),
                fourcc=str(profile.get("fourcc", "MJPG")),
            )

    def start(self) -> None:
        for worker in self.workers.values():
            worker.start()

    def snapshots(self, max_age_s: float | None = None) -> dict[str, CameraFrame]:
        now = time.monotonic()
        result = {role: self.workers[index].snapshot() for role, index in self.mapping.items()}
        if max_age_s is not None:
            stale = [role for role, sample in result.items() if now - sample.captured_monotonic > max_age_s]
            if stale:
                raise RuntimeError(f"Stale camera frames: {stale}")
        return result

    def snapshots_partial(
        self, max_age_s: float | None = None
    ) -> tuple[dict[str, CameraFrame], dict[str, str]]:
        """Return every healthy stream without hiding it behind another stream's failure."""
        now = time.monotonic()
        result: dict[str, CameraFrame] = {}
        errors: dict[str, str] = {}
        for role, index in self.mapping.items():
            try:
                sample = self.workers[index].snapshot()
                if max_age_s is not None and now - sample.captured_monotonic > max_age_s:
                    raise RuntimeError(f"stale for {now - sample.captured_monotonic:.2f}s")
                result[role] = sample
            except Exception as exc:
                errors[role] = str(exc)
        return result, errors

    def swap_wrists(self) -> None:
        self.mapping["left_wrist"], self.mapping["right_wrist"] = (
            self.mapping["right_wrist"], self.mapping["left_wrist"]
        )

    def stop(self) -> None:
        for worker in self.workers.values():
            worker.stop()


class TrajectoryWriter:
    """Persist control samples while treating every camera stream as best-effort."""

    def __init__(
        self,
        root: Path,
        name: str,
        metadata: dict[str, Any],
        *,
        jpeg_quality: int = 92,
        queue_seconds: int = 5,
        fps: int = 15,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        stem = safe_name(name)
        folder = self.root / stem
        suffix = 1
        while folder.exists():
            folder = self.root / f"{stem}_{suffix:02d}"
            suffix += 1
        folder.mkdir()
        self.folder = folder
        for role in CAMERA_ROLES:
            (folder / "images" / role).mkdir(parents=True)
        self._incomplete = folder / ".incomplete"
        self._incomplete.write_text("recording\n", encoding="utf-8")
        self._trajectory_path = folder / "trajectory.jsonl"
        self._metadata = dict(metadata)
        self._metadata.update({"name": folder.name, "created_at": utc_now(), "complete": False})
        self._jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(2, int(fps) * int(queue_seconds)))
        self._error: Exception | None = None
        self._count = 0
        self._camera_frame_counts = {role: 0 for role in CAMERA_ROLES}
        self._thread = threading.Thread(target=self._run, name="trajectory-writer", daemon=True)
        self._thread.start()

    def add(self, sample: dict[str, Any], frames: dict[str, CameraFrame]) -> None:
        if self._error is not None:
            raise RuntimeError(f"Trajectory writer failed: {self._error}") from self._error
        unknown = set(frames) - set(CAMERA_ROLES)
        if unknown:
            raise ValueError(f"Unknown camera roles: {sorted(unknown)}")
        payload = (dict(sample), dict(frames))
        try:
            self._queue.put_nowait(payload)
        except queue.Full as exc:
            raise RuntimeError("Image writer cannot keep up; recording stopped without dropping frames") from exc

    def _run(self) -> None:
        try:
            with self._trajectory_path.open("w", encoding="utf-8", newline="\n") as stream:
                while True:
                    item = self._queue.get()
                    if item is None:
                        self._queue.task_done()
                        break
                    sample, frames = item
                    index = self._count
                    image_paths = {}
                    camera_meta = {}
                    for role, camera_sample in frames.items():
                        relative = Path("images") / role / f"{index:06d}.jpg"
                        output = self.folder / relative
                        ok, encoded = cv2.imencode(".jpg", camera_sample.frame, self._jpeg_params)
                        if not ok:
                            raise RuntimeError(f"Could not encode {output}")
                        # cv2.imwrite on Windows cannot reliably handle a user
                        # profile containing Chinese characters. Python's
                        # Path.write_bytes uses the native wide-character API.
                        output.write_bytes(encoded.tobytes())
                        image_paths[role] = relative.as_posix()
                        camera_meta[role] = {
                            "sequence": camera_sample.sequence,
                            "captured_monotonic": camera_sample.captured_monotonic,
                            "shape": list(camera_sample.frame.shape),
                        }
                        self._camera_frame_counts[role] += 1
                    sample["frame_index"] = index
                    sample["images"] = image_paths
                    sample["camera"] = camera_meta
                    sample["missing_cameras"] = [role for role in CAMERA_ROLES if role not in frames]
                    stream.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    self._count += 1
                    self._queue.task_done()
        except Exception as exc:
            self._error = exc

    def close(self, *, completed: bool, duration_s: float, note: str = "") -> Path:
        self._queue.put(None)
        self._thread.join(timeout=120.0)
        if self._thread.is_alive():
            raise RuntimeError("Timed out waiting for image writer")
        if self._error is not None:
            raise RuntimeError(f"Trajectory writer failed: {self._error}") from self._error
        self._metadata.update(
            {
                "complete": bool(completed),
                "sample_count": self._count,
                "duration_s": float(duration_s),
                "finished_at": utc_now(),
                "note": str(note),
                "camera_policy": "best_effort",
                "camera_frame_counts": dict(self._camera_frame_counts),
                "camera_complete_roles": [
                    role for role, count in self._camera_frame_counts.items() if count == self._count
                ],
                "camera_incomplete_roles": [
                    role for role, count in self._camera_frame_counts.items() if count != self._count
                ],
            }
        )
        (self.folder / "metadata.json").write_text(
            json.dumps(self._metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if completed:
            self._incomplete.unlink(missing_ok=True)
        return self.folder


def load_trajectory(folder: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if not metadata.get("complete") or (folder / ".incomplete").exists():
        raise ValueError(f"Trajectory is incomplete: {folder}")
    samples = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    if not samples:
        raise ValueError(f"Trajectory has no samples: {folder}")
    previous = -1.0
    for sample in samples:
        timestamp = float(sample["t"])
        if timestamp < previous:
            raise ValueError(f"Non-monotonic trajectory time in {folder}")
        previous = timestamp
        validate_pose(sample["follower_actual"])
        validate_pose(sample["follower_goal"])
        images = sample.get("images", {})
        unknown = set(images) - set(CAMERA_ROLES)
        if unknown:
            raise ValueError(f"Unknown camera roles in {folder}: {sorted(unknown)}")
        for role, relative in images.items():
            image = folder / relative
            if not image.is_file():
                raise ValueError(f"Missing image {image}")
    return metadata, samples


def list_recordings(root: Path) -> list[dict[str, Any]]:
    result = []
    root = Path(root)
    if not root.exists():
        return result
    for metadata_path in root.glob("*/metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("complete") and not (metadata_path.parent / ".incomplete").exists():
                metadata["folder"] = str(metadata_path.parent)
                result.append(metadata)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    result.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return result


class BimanualHardware:
    """Two leader/follower SO-101 pairs with relative-start teleoperation."""

    def __init__(self, config: dict[str, Any], *, haptic_torque_limit: int = 100) -> None:
        self.config = config
        self.haptic_torque_limit = int(haptic_torque_limit)
        self.pairs: dict[str, tuple[Any, Any]] = {}
        self.connected = False
        self.followers_armed = False
        self.haptic_active: set[str] = set()
        self.original_haptic_limits: dict[str, int] = {}
        self.teleop: dict[str, Any] | None = None
        self._safety_cycle = 0

    def connect(self) -> dict[str, dict[str, float]]:
        if self.connected:
            return self.read_followers()
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

        try:
            for side in SIDES:
                assert_unchanged_ports(self.config, side)
                leader = SO101Leader(
                    SO101LeaderConfig(
                        port=self.config[f"leader_{side}"], id=f"{self.config['leader_id']}_{side}"
                    )
                )
                follower = SO101Follower(
                    SO101FollowerConfig(
                        port=self.config[f"follower_{side}"],
                        id=f"{self.config['follower_id']}_{side}",
                        cameras={},
                    )
                )
                self.pairs[side] = (leader.bus, follower.bus)
            for side in SIDES:
                leader_bus, follower_bus = self.pairs[side]
                leader_bus.connect()
                follower_bus.connect()
                check_bus(leader_bus, f"leader_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
                check_bus(follower_bus, f"follower_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
                self.original_haptic_limits[side] = configure_haptic(
                    leader_bus, self.haptic_torque_limit
                )
            self.connected = True
            return self.read_followers()
        except Exception:
            self.close()
            raise

    def connect_followers_only(self) -> dict[str, dict[str, float]]:
        """Connect execution arms without requiring either leader arm."""
        if self.connected:
            return self.read_followers()
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

        try:
            for side in SIDES:
                assert_unchanged_ports(self.config, side)
                follower = SO101Follower(
                    SO101FollowerConfig(
                        port=self.config[f"follower_{side}"],
                        id=f"{self.config['follower_id']}_{side}",
                        cameras={},
                    )
                )
                self.pairs[side] = (None, follower.bus)
            for side in SIDES:
                follower_bus = self.pairs[side][1]
                follower_bus.connect()
                check_bus(follower_bus, f"follower_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
            self.connected = True
            return self.read_followers()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _read(bus: Any) -> dict[str, float]:
        values = {joint: float(value) for joint, value in bus.sync_read("Present_Position").items()}
        if set(values) != set(JOINTS) or any(not math.isfinite(value) for value in values.values()):
            raise RuntimeError("Incomplete or non-finite six-joint read")
        return values

    def read_leaders(self) -> dict[str, dict[str, float]]:
        return validate_pose({side: self._read(self.pairs[side][0]) for side in SIDES})

    def read_followers(self) -> dict[str, dict[str, float]]:
        return validate_pose({side: self._read(self.pairs[side][1]) for side in SIDES})

    def arm_followers(self) -> dict[str, dict[str, float]]:
        if self.followers_armed:
            return self.read_followers()
        pose = self.read_followers()
        for side in SIDES:
            follower_bus = self.pairs[side][1]
            follower_bus.sync_write("Goal_Position", pose[side])
        for side in SIDES:
            follower_bus = self.pairs[side][1]
            for joint in JOINTS:
                follower_bus.enable_torque(joint)
        self.followers_armed = True
        after = self.read_followers()
        if pose_distance(pose, after) > 2.0:
            self.disable_followers()
            raise RuntimeError("Unexpected follower motion while enabling torque")
        return after

    def _check_live_safety(self) -> None:
        if self._safety_cycle % 5:
            self._safety_cycle += 1
            return
        for side in SIDES:
            follower_bus = self.pairs[side][1]
            raw = follower_bus.sync_read("Present_Position", normalize=False)
            for joint in JOINTS:
                cal = follower_bus.calibration[joint]
                if not cal.range_min - RAW_CALIBRATION_TOLERANCE <= raw[joint] <= cal.range_max + RAW_CALIBRATION_TOLERANCE:
                    raise RuntimeError(f"{side}/{joint} left calibrated range")
                if follower_bus.read("Torque_Enable", joint, normalize=False) != 1:
                    raise RuntimeError(f"Unexpected torque loss on {side}/{joint}")
        self._safety_cycle += 1

    def write_goals(self, goals: dict[str, dict[str, float]]) -> None:
        goals = validate_pose(goals)
        if not self.followers_armed:
            self.arm_followers()
        self._check_live_safety()
        write_bimanual_goals({side:self.pairs[side][1] for side in SIDES},goals)

    def start_teleop(self) -> None:
        self.arm_followers()
        leader_start = self.read_leaders()
        follower_start = self.read_followers()
        self.teleop = {
            "leader_start": leader_start,
            "follower_start": follower_start,
            "gripper_offset": {
                side: follower_start[side]["gripper"] - leader_start[side]["gripper"] for side in SIDES
            },
            "guards": {side: ContactAwareGripper() for side in SIDES},
        }

    def teleop_step(self) -> dict[str, Any]:
        if self.teleop is None:
            raise RuntimeError("Teleoperation has not started")
        leader_read_started = time.monotonic()
        leaders = self.read_leaders()
        follower_read_started = time.monotonic()
        follower_read_perf = time.perf_counter()
        followers = self.read_followers()
        follower_read_duration = time.perf_counter() - follower_read_perf
        follower_read_completed = time.monotonic()
        goals: dict[str, dict[str, float]] = {}
        events = []
        for side in SIDES:
            goal = {}
            for joint in JOINTS:
                if joint == "gripper":
                    desired = clamp(
                        leaders[side][joint] + self.teleop["gripper_offset"][side], 0.0, 100.0
                    )
                    decision = self.teleop["guards"][side].update(
                        leader=leaders[side][joint], desired=desired, follower=followers[side][joint]
                    )
                    goal[joint] = decision.target
                    if decision.event:
                        events.append(f"{side}/gripper:{decision.event}")
                    if decision.engage_haptic and side not in self.haptic_active:
                        engage_haptic(
                            self.pairs[side][0], leaders[side][joint], self.haptic_torque_limit
                        )
                        self.haptic_active.add(side)
                    if decision.release_haptic and side in self.haptic_active:
                        release_haptic(self.pairs[side][0])
                        self.haptic_active.remove(side)
                else:
                    delta = leaders[side][joint] - self.teleop["leader_start"][side][joint]
                    goal[joint] = clamp(
                        self.teleop["follower_start"][side][joint] + delta, -100.0, 100.0
                    )
            goals[side] = goal
        goal_write_started = time.monotonic()
        goal_write_perf = time.perf_counter()
        self.write_goals(goals)
        goal_write_duration = time.perf_counter() - goal_write_perf
        goal_write_completed = time.monotonic()
        return {
            "leader_actual": leaders,
            "follower_actual": followers,
            "follower_goal": goals,
            "events": events,
            "leader_read_started_monotonic": leader_read_started,
            "follower_read_started_monotonic": follower_read_started,
            "follower_read_completed_monotonic": follower_read_completed,
            "follower_read_duration_s": follower_read_duration,
            "goal_write_started_monotonic": goal_write_started,
            "goal_write_completed_monotonic": goal_write_completed,
            "goal_write_duration_s": goal_write_duration,
        }

    def stop_teleop(self) -> None:
        for side in list(self.haptic_active):
            release_haptic(self.pairs[side][0])
            self.haptic_active.remove(side)
        self.teleop = None

    def disable_followers(self) -> None:
        self.stop_teleop()
        for side in SIDES:
            if side not in self.pairs:
                continue
            bus = self.pairs[side][1]
            if bus.is_connected:
                for joint in JOINTS:
                    try:
                        bus.disable_torque(joint)
                    except Exception:
                        pass
        self.followers_armed = False

    def close(self) -> None:
        try:
            self.disable_followers()
        finally:
            for side in reversed(SIDES):
                if side not in self.pairs:
                    continue
                leader_bus, follower_bus = self.pairs[side]
                if leader_bus is not None and leader_bus.is_connected and side in self.original_haptic_limits:
                    try:
                        restore_haptic_limit(leader_bus, self.original_haptic_limits[side])
                    except Exception:
                        pass
                if follower_bus.is_connected:
                    try:
                        follower_bus.disconnect(disable_torque=True)
                    except Exception:
                        pass
                if leader_bus is not None and leader_bus.is_connected:
                    try:
                        leader_bus.disconnect(disable_torque=True)
                    except Exception:
                        pass
            self.connected = False
            self.pairs.clear()


class FakeBimanualHardware:
    """Deterministic no-hardware backend for UI and storage smoke tests."""

    def __init__(self) -> None:
        self.connected = False
        self.followers_armed = False
        self.pose = {side: {joint: 50.0 if joint == "gripper" else 0.0 for joint in JOINTS} for side in SIDES}
        self._start = time.monotonic()

    def connect(self) -> dict[str, dict[str, float]]:
        self.connected = True
        return self.read_followers()

    def read_followers(self) -> dict[str, dict[str, float]]:
        return validate_pose(json.loads(json.dumps(self.pose)))

    def read_leaders(self) -> dict[str, dict[str, float]]:
        elapsed = time.monotonic() - self._start
        result = self.read_followers()
        result["left"]["shoulder_pan"] = 15.0 * math.sin(elapsed)
        result["right"]["shoulder_pan"] = -15.0 * math.sin(elapsed)
        return result

    def arm_followers(self) -> dict[str, dict[str, float]]:
        self.followers_armed = True
        return self.read_followers()

    def write_goals(self, goals: dict[str, dict[str, float]]) -> None:
        self.followers_armed = True
        self.pose = validate_pose(goals)

    def start_teleop(self) -> None:
        self.arm_followers()

    def teleop_step(self) -> dict[str, Any]:
        leaders = self.read_leaders()
        self.pose = leaders
        return {
            "leader_actual": leaders,
            "follower_actual": self.read_followers(),
            "follower_goal": self.read_followers(),
            "events": [],
        }

    def stop_teleop(self) -> None:
        return

    def disable_followers(self) -> None:
        self.followers_armed = False

    def close(self) -> None:
        self.disable_followers()
        self.connected = False


def remove_incomplete_recording(folder: Path) -> None:
    """Delete only a known incomplete trajectory directory."""
    folder = Path(folder).resolve()
    if not (folder / ".incomplete").is_file():
        raise ValueError(f"Refusing to remove a complete or unknown folder: {folder}")
    shutil.rmtree(folder)
