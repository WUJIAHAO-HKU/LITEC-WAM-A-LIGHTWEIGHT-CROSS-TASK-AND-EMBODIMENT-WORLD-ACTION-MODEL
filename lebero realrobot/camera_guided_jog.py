"""Interactive, camera-observed joint jogging for deliberate recovery moves.

The process keeps follower torque enabled between commands so an inspection
snapshot does not make either arm sag.  Commands are read from stdin:

  snapshot
  status
  geometry   # fresh 2D bottle/cap observations; no motion
  watch SIDE X Y WIDTH HEIGHT   # track object ROI in that wrist camera
  unwatch SIDE
  pose SIDE PAN LIFT ELBOW WRIST_FLEX WRIST_ROLL GRIPPER SECONDS
  set SIDE JOINT VALUE SECONDS
  jog SIDE JOINT DELTA SECONDS
  ref SIDE FRAME SECONDS
  refhold SIDE FRAME SECONDS
  refboth FRAME SECONDS
  refbothhold FRAME SECONDS
  replay START_FRAME END_FRAME SPEED
  forcegrip SIDE VALUE SECONDS
  pulsegrip SIDE VALUE STEP MAX_PULSES
  squeeze_bottle left   # ONLY after visible bottle contact; no grasp certificate
  home SECONDS
  success   # transactional mode: retain the complete attempt
  failure   # transactional mode: erase the complete attempt
  quit
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from bimanual_recording import BimanualHardware, CameraHub, JOINTS, SIDES, load_trajectory, validate_pose
from bottle_vision import detect_bottle, read_bgr
from contact_aware_gripper import ContactAwareGripper
from bottle_geometry import detect_scene, compare_geometry
from bottle_task_control import GripperHolds, interpolate_holding_pose
from wrist_feedback import WristMonitor
from idle_command_reader import commands_with_idle_poll
from task_thermal_preflight import check_start_temperatures


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "recordings" / "trajectory_20260918_180032"


def finalize_transactional_attempt(run: Path, timestamp: str, outcome: str | None) -> Path | None:
    """Atomically retain a successful attempt or erase every failed/aborted frame."""

    if outcome != "success":
        if run.exists():
            shutil.rmtree(run)
        return None

    destination = run.parent / f"success_{timestamp}"
    if destination.exists():
        raise FileExistsError(destination)
    run.rename(destination)
    return destination


class ContinuousCameraRecorder:
    """Record healthy camera streams without opening a second capture handle."""

    def __init__(self, hub: CameraHub, run: Path, fps: int, roles=("front", "left_wrist")) -> None:
        self.hub = hub
        self.fps = max(1, int(fps))
        self.roles = tuple(roles)
        self.root = run / "continuous"
        self.root.mkdir(parents=True, exist_ok=True)
        for role in self.roles:
            (self.root / "images" / role).mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._last_sequences = {role: -1 for role in self.roles}
        self._counts = {role: 0 for role in self.roles}
        self._manifest = (self.root / "frames.jsonl").open("w", encoding="utf-8")
        self.errors: list[str] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="continuous-camera-recorder", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.fps
        started = time.monotonic()
        try:
            while not self._stop.is_set():
                loop_started = time.monotonic()
                frames, _ = self.hub.snapshots_partial(max_age_s=2.0)
                for role in self.roles:
                    sample = frames.get(role)
                    if sample is None or sample.sequence == self._last_sequences[role]:
                        continue
                    self._last_sequences[role] = sample.sequence
                    index = self._counts[role]
                    self._counts[role] += 1
                    height, width = sample.frame.shape[:2]
                    writer = self._writers.get(role)
                    if writer is None:
                        path = self.root / f"{role}.mp4"
                        writer = cv2.VideoWriter(
                            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"could not open video writer for {role}: {path}")
                        self._writers[role] = writer
                    writer.write(sample.frame)
                    image_path = self.root / "images" / role / f"{index:06d}.jpg"
                    ok, encoded = cv2.imencode(".jpg", sample.frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if not ok:
                        raise RuntimeError(f"could not encode continuous frame for {role}")
                    image_path.write_bytes(encoded.tobytes())
                    record = {
                        "role": role,
                        "frame_index": index,
                        "camera_sequence": sample.sequence,
                        "elapsed_s": sample.captured_monotonic - started,
                        "captured_monotonic": sample.captured_monotonic,
                        "image": str(image_path.relative_to(self.root)),
                        "focus": sample.focus_score,
                    }
                    self._manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._manifest.flush()
                self._stop.wait(max(0.0, period - (time.monotonic() - loop_started)))
        except Exception as exc:
            self.errors.append(str(exc))

    def stop(self) -> dict[str, object]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        for writer in self._writers.values():
            writer.release()
        self._manifest.close()
        summary = {
            "root": str(self.root),
            "videos": {
                role: str(self.root / f"{role}.mp4")
                for role in self.roles
                if role in self._writers
            },
            "frame_counts": self._counts,
            "errors": self.errors,
        }
        (self.root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


def wait_front(hub: CameraHub, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frames, _ = hub.snapshots_partial(max_age_s=2.0)
        if "front" in frames:
            return
        time.sleep(0.1)
    raise RuntimeError("front camera did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCE,
        help="Recorded trajectory whose keyframes are used by ref/refboth commands",
    )
    parser.add_argument(
        "--transactional",
        action="store_true",
        help=(
            "Write to a temporary attempt directory; the `success` command keeps it, "
            "while `failure`, `quit`, or an exception removes it completely."
        ),
    )
    parser.add_argument("--preview-before-arm", action="store_true",
                        help="Save fresh camera previews, then wait for start before enabling motors.")
    parser.add_argument(
        "--require-bottle-reachable",
        action="store_true",
        help="Abort before enabling follower torque unless the bottle is confidently inside the learned grasp envelope.",
    )
    parser.add_argument(
        "--require-bottle-task-ready",
        action="store_true",
        help="Abort before enabling follower torque unless bottle position, orientation, and scale match the successful start state.",
    )
    parser.add_argument(
        "--bottle-reference",
        type=Path,
        default=ROOT / "recordings" / "trajectory_20260919_012544" / "images" / "front" / "000000.jpg",
        help="Successful front-camera start frame used to localize the bottle.",
    )
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    active_roles = tuple(config.get("autonomous_camera_roles", ("front", "left_wrist")))
    if not {"front", "left_wrist"} <= set(active_roles) or not set(active_roles) <= set(config["cameras"]):
        raise ValueError("Autonomous cameras must include front and left_wrist")
    reference = args.reference.resolve()
    _, samples = load_trajectory(reference)
    hardware = BimanualHardware(config)
    cameras = CameraHub(
        config["cameras"],
        int(config.get("width", 640)),
        int(config.get("height", 480)),
        int(config.get("fps", 15)),
        config.get("camera_profiles", {}),
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f".attempt_{timestamp}" if args.transactional else timestamp
    run = ROOT / "guided_recovery" / dirname
    run.mkdir(parents=True)
    snapshot_id = 0
    recorder_fps = int(
        config.get("camera_profiles", {}).get("front", {}).get("fps", config.get("fps", 15))
    )
    recorder = ContinuousCameraRecorder(
        cameras,
        run,
        recorder_fps,
        roles=active_roles,
    )
    outcome: str | None = None
    holds = GripperHolds()
    wrist_monitors = {}
    image_servos = {}
    last_written_pose = None
    strength_restore = {}
    grip_config = config.get("autonomous_gripper", {})
    grip_guards = {
        side: ContactAwareGripper(
            gap_threshold=float(grip_config.get("gap_threshold", 1.2)),
            motion_epsilon=float(grip_config.get("motion_epsilon", 0.2)),
            confirmation_cycles=int(grip_config.get("confirmation_cycles", 2)),
            preload=float(grip_config.get("preload", 0.0)),
            max_command_gap=float(grip_config.get("max_command_gap", 2.0)),
        )
        for side in SIDES
    }

    def save_snapshot(label: str = "view") -> None:
        nonlocal snapshot_id
        payload = {}
        requested_at = time.monotonic()
        deadline = requested_at + 3.0
        while True:
            frames, errors = cameras.snapshots_partial(max_age_s=0.6)
            frames = {role: sample for role, sample in frames.items()
                      if sample.captured_monotonic >= requested_at}
            if "front" in frames and "left_wrist" in frames:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Fresh front/wrist snapshot unavailable: {errors}")
            time.sleep(0.05)
        for role, sample in frames.items():
            path = run / f"{snapshot_id:03d}_{label}_{role}.jpg"
            ok, encoded = cv2.imencode(".jpg", sample.frame)
            if not ok:
                raise RuntimeError(f"could not encode {role}")
            path.write_bytes(encoded.tobytes())
            payload[role] = {"path": str(path), "focus": sample.focus_score,
                             "sequence": sample.sequence,
                             "age_s": round(time.monotonic() - sample.captured_monotonic, 3),
                             "saved_at": datetime.now().isoformat()}
        payload["errors"] = {role: error for role, error in errors.items() if role in active_roles}
        payload["wrist_observations"] = {side: monitor.snapshot() for side, monitor in wrist_monitors.items()}
        print("SNAPSHOT " + json.dumps(payload, ensure_ascii=False), flush=True)
        snapshot_id += 1

    def move(target, seconds: float) -> None:
        target = validate_pose(target)
        start = hardware.read_followers()
        prior_command = {side: dict(joints) for side,joints in last_written_pose.items()}
        hz = 10.0
        steps = max(2, int(round(max(0.2, seconds) * hz)))
        for index in range(1, steps + 1):
            alpha = index / steps
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            goal = interpolate_holding_pose(start, prior_command, target, alpha)
            feedback = hardware.read_followers()
            for side in SIDES:
                requested = goal[side]["gripper"]
                decision = grip_guards[side].update(
                    leader=requested,
                    desired=requested,
                    follower=feedback[side]["gripper"],
                )
                goal[side]["gripper"] = decision.target
                if decision.event:
                    print(f"GRIPPER {side} {decision.event} at {feedback[side]['gripper']:.2f}", flush=True)
            write_observed_goals(goal)
            time.sleep(1.0 / hz)
        for _ in range(5):
            feedback = hardware.read_followers()
            guarded_target = {side: dict(target[side]) for side in SIDES}
            for side in SIDES:
                requested = guarded_target[side]["gripper"]
                decision = grip_guards[side].update(
                    leader=requested,
                    desired=requested,
                    follower=feedback[side]["gripper"],
                )
                guarded_target[side]["gripper"] = decision.target
                if decision.event:
                    print(f"GRIPPER {side} {decision.event} at {feedback[side]['gripper']:.2f}", flush=True)
            write_observed_goals(guarded_target)
            time.sleep(1.0 / hz)
        actual = hardware.read_followers()
        for side in set(strength_restore) | set(holds.compression_preloads):
            if target[side]["gripper"] > holds.targets.get(side, target[side]["gripper"]) + 2:
                restore_strength(side)
        print("POSE " + json.dumps(actual, ensure_ascii=False), flush=True)
        save_snapshot("after")

    def target_pose():
        if last_written_pose is None:
            raise RuntimeError("Holding commands have not been initialized")
        return holds.apply(last_written_pose)

    def check_live_cameras():
        frames, errors = cameras.snapshots_partial(max_age_s=0.6)
        if "front" not in frames or "left_wrist" not in frames:
            raise RuntimeError(f"Required live observation lost: {errors}")

    def write_observed_goals(goal):
        nonlocal last_written_pose
        check_live_cameras()
        hardware.write_goals(goal)
        last_written_pose = {side: dict(joints) for side,joints in goal.items()}

    def telemetry():
        result = {}
        registers = ("Goal_Position", "Present_Position", "Present_Load", "Present_Current",
                     "Present_Voltage", "Present_Temperature", "Torque_Limit", "Torque_Enable")
        for side, (_, bus) in hardware.pairs.items():
            result[side] = {}
            for joint in ("shoulder_lift", "elbow_flex", "gripper"):
                result[side][joint] = {name: bus.read(name, joint, normalize=False, num_retry=2)
                                     for name in registers}
        payload = {"saved_at": datetime.now().isoformat(), "units": "raw_registers_not_calibrated_force", "motors": result}
        with (run / "motor_telemetry.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload)+"\n")
        print("TELEMETRY " + json.dumps(payload), flush=True)

    def observe_idle_temperature():
        # Runs on the same thread as all bus access, never on the stdin thread.
        # Alert without releasing a possibly suspended bottle or moving blind.
        try:
            values = {side: {joint: int(bus.read("Present_Temperature", joint,
                       normalize=False, num_retry=2)) for joint in JOINTS}
                       for side, (_, bus) in hardware.pairs.items()}
            maximum = max(t for joints in values.values() for t in joints.values())
            print("IDLE_THERMAL " + json.dumps({"time": datetime.now().isoformat(),
                  "maximum": maximum, "motors": values,
                  "action": "inspect_and_place_to_cool" if maximum >= 53 else "observe",
                  "motion_issued": False}), flush=True)
        except Exception as exc:
            print("IDLE_HEALTH_READ_FAILED " + str(exc) +
                  "; inspect immediately; no automatic release or motion", flush=True)

    def restore_strength(side):
        bus = hardware.pairs[side][1]
        if side in strength_restore:
            limit = strength_restore[side]
            bus.write("Torque_Limit", "gripper", limit, normalize=False, num_retry=2)
            if bus.read("Torque_Limit", "gripper", normalize=False) != limit:
                raise RuntimeError("Could not restore original gripper output limit")
            strength_restore.pop(side)
        holds.compression_preloads.pop(side, None)
        grip_guards[side] = ContactAwareGripper(**grip_config)

    # Initialize UVC devices sequentially: concurrent DirectShow opens can fail.
    for role in active_roles:
        worker = cameras.workers[cameras.mapping[role]]
        worker.start()
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            try:
                worker.snapshot()
                break
            except RuntimeError:
                time.sleep(0.1)
    try:
        wait_front(cameras)
        recorder.start()
        if args.preview_before_arm:
            save_snapshot("prearm")
            if input("PREARM: type start to enable holding at current positions: ").strip() != "start":
                return
        check_live_cameras()
        if args.require_bottle_reachable or args.require_bottle_task_ready:
            frames, errors = cameras.snapshots_partial(max_age_s=2.0)
            front = frames.get("front")
            if front is None:
                raise RuntimeError(f"Bottle preflight has no front frame: {errors.get('front', 'unknown error')}")
            reference_image = read_bgr(args.bottle_reference.resolve())
            detection, _ = detect_bottle(reference_image, front.frame)
            print(
                "BOTTLE_PREFLIGHT "
                + json.dumps(None if detection is None else detection.__dict__, ensure_ascii=False),
                flush=True,
            )
            save_snapshot("bottle_preflight")
            if detection is None:
                raise RuntimeError("Bottle could not be localized; follower torque was not enabled")
            if not detection.reachable:
                raise RuntimeError(
                    "Bottle is outside the demonstrated reachable grasp envelope; "
                    "follower torque was not enabled"
                )
            if args.require_bottle_task_ready and not detection.task_ready:
                raise RuntimeError(
                    "Bottle is reachable but not aligned with the successful start state; "
                    "follower torque was not enabled"
                )
        hardware.connect_followers_only()
        initial_temperatures = {side: {joint: int(bus.read("Present_Temperature", joint, normalize=False))
                               for joint in JOINTS} for side, (_, bus) in hardware.pairs.items()}
        thermal_limits = {side: {joint: int(bus.read("Max_Temperature_Limit", joint, normalize=False))
                          for joint in JOINTS} for side, (_, bus) in hardware.pairs.items()}
        print("THERMAL_PREFLIGHT " + json.dumps({"temperatures": initial_temperatures,
              "hardware_limits": thermal_limits, "application_start_limit": 52}), flush=True)
        check_start_temperatures(initial_temperatures, thermal_limits)
        last_written_pose = hardware.arm_followers()
        gripper_torque_limit = int(config.get("follower_gripper_torque_limit", 350))
        for side in SIDES:
            bus = hardware.pairs[side][1]
            maximum = int(bus.read("Max_Torque_Limit", "gripper", normalize=False, num_retry=2))
            if not 1 <= gripper_torque_limit <= maximum:
                raise RuntimeError(
                    f"Invalid follower gripper torque limit {gripper_torque_limit}; max={maximum}"
                )
            bus.write(
                "Torque_Limit",
                "gripper",
                gripper_torque_limit,
                normalize=False,
                num_retry=2,
            )
            actual_limit = int(bus.read("Torque_Limit", "gripper", normalize=False, num_retry=2))
            if actual_limit != gripper_torque_limit:
                raise RuntimeError(
                    f"{side} follower gripper torque limit write failed: {actual_limit}"
                )
        print(f"GRIPPER_TORQUE_LIMIT {gripper_torque_limit}", flush=True)
        print(f"READY run={run} reference={reference}", flush=True)
        save_snapshot("initial")
        for raw in commands_with_idle_poll(sys.stdin, observe_idle_temperature):
            parts = raw.strip().split()
            if not parts:
                continue
            command = parts[0].lower()
            if command == "snapshot":
                save_snapshot("manual")
            elif command == "geometry":
                save_snapshot("geometry")
                frames, _ = cameras.snapshots_partial(max_age_s=0.6)
                observation = detect_scene(frames["front"].frame)
                comparison = compare_geometry(detect_scene(read_bgr(args.bottle_reference.resolve())), observation)
                print("GEOMETRY " + json.dumps(comparison), flush=True)
            elif command == "status":
                print("POSE " + json.dumps(hardware.read_followers(), ensure_ascii=False), flush=True)
                print("WRIST_FEEDBACK " + json.dumps({side: monitor.snapshot() for side, monitor in wrist_monitors.items()}), flush=True)
            elif command == "telemetry":
                telemetry()
            elif command == "calibrate" and len(parts) == 6:
                from online_image_servo import OnlineImageServo
                side = parts[1]
                if side not in SIDES or f"{side}_wrist" not in active_roles:
                    print("CALIBRATION_REJECTED: selected wrist is not active", flush=True)
                    continue
                servo = OnlineImageServo(side, cameras.workers[cameras.mapping[f"{side}_wrist"]],
                    hardware.read_followers, target_pose, move, run / f"calibration_{side}_{snapshot_id}")
                image_servos[side] = servo
                try:
                    print("CALIBRATION " + json.dumps(servo.fit(tuple(map(int,parts[2:])))), flush=True)
                except (ValueError, RuntimeError) as exc:
                    print(f"CALIBRATION_REJECTED: {exc}", flush=True)
            elif command == "align" and len(parts) == 4:
                try:
                    print("ALIGN " + json.dumps(image_servos[parts[1]].correct(tuple(map(float,parts[2:])))), flush=True)
                except (KeyError, ValueError, RuntimeError) as exc:
                    print(f"ALIGN_REJECTED: {exc}", flush=True)
            elif command == "watch" and len(parts) == 6:
                side = parts[1]
                if side not in SIDES:
                    raise ValueError(side)
                try:
                    monitor = WristMonitor(cameras.workers[cameras.mapping[f"{side}_wrist"]], tuple(map(int, parts[2:])))
                except Exception as exc:
                    print(f"WATCH_REJECTED {side}: {exc}", flush=True)
                    continue
                if side in wrist_monitors:
                    wrist_monitors[side].stop()
                wrist_monitors[side] = monitor
                monitor.start()
                print(f"WATCH_STARTED {side}; observations only, not a grasp certificate", flush=True)
            elif command == "unwatch" and len(parts) == 2:
                monitor = wrist_monitors.pop(parts[1], None)
                if monitor is not None:
                    monitor.stop()
            elif command == "pose" and len(parts) == 9:
                side = parts[1]
                if side not in SIDES:
                    raise ValueError(side)
                target = target_pose()
                values = [float(value) for value in parts[2:8]]
                target[side] = dict(zip(JOINTS, values))
                move(target, float(parts[8]))
                holds.latch(side, values[-1], hardware.read_followers()[side]["gripper"])
            elif command in {"set", "jog"} and len(parts) == 5:
                side, joint = parts[1], parts[2]
                if side not in SIDES or joint not in JOINTS:
                    raise ValueError(f"{side}/{joint}")
                target = target_pose()
                value = float(parts[3])
                target[side][joint] = value if command == "set" else target[side][joint] + value
                move(target, float(parts[4]))
                if joint == "gripper":
                    holds.latch(side, target[side]["gripper"], hardware.read_followers()[side]["gripper"])
            elif command in {"ref", "refhold"} and len(parts) == 4:
                side, frame = parts[1], int(parts[2])
                if side not in SIDES or not 0 <= frame < len(samples):
                    raise ValueError(f"{side}/{frame}")
                target = target_pose()
                held_gripper = target[side]["gripper"]
                target[side] = validate_pose(samples[frame]["follower_goal"])[side]
                if command == "refhold":
                    target[side]["gripper"] = held_gripper
                move(target, float(parts[3]))
                holds.latch(side, target[side]["gripper"], hardware.read_followers()[side]["gripper"])
            elif command in {"refboth", "refbothhold"} and len(parts) == 3:
                frame = int(parts[1])
                if not 0 <= frame < len(samples):
                    raise ValueError(frame)
                current = target_pose()
                target = validate_pose(samples[frame]["follower_goal"])
                if command == "refbothhold":
                    for side in SIDES:
                        target[side]["gripper"] = current[side]["gripper"]
                move(target, float(parts[2]))
                settled = hardware.read_followers()
                for side in SIDES:
                    holds.latch(side, target[side]["gripper"], settled[side]["gripper"])
            elif command == "replay" and len(parts) == 4:
                first, last = int(parts[1]), int(parts[2])
                speed = float(parts[3])
                if not 0 <= first <= last < len(samples) or speed <= 0:
                    raise ValueError(f"invalid replay range/speed: {first} {last} {speed}")
                previous_t = float(samples[first].get("t", 0.0))
                minimum_grasp = {"left": 30.5, "right": 20.0}
                issued_grip = {
                    side: hardware.read_followers()[side]["gripper"] for side in SIDES
                }
                for frame in range(first, last + 1):
                    # Reproduce the geometry the demonstrator actually achieved,
                    # not the transient command/servo lag.  Gripper force is the
                    # exception: retain the demonstrated command so compliant
                    # objects receive the same squeeze as during data collection.
                    recorded_command = validate_pose(samples[frame]["follower_goal"])
                    recorded_actual = validate_pose(samples[frame]["follower_actual"])
                    target = {side: dict(recorded_command[side]) for side in SIDES}
                    # The goal-space left path was empirically the one that
                    # enclosed the bottle in the live setup.  For the right
                    # cap hand, reproduce the pose that was actually reached.
                    for joint in JOINTS:
                        if joint != "gripper":
                            target["right"][joint] = recorded_actual["right"][joint]
                    feedback = hardware.read_followers()
                    for side in SIDES:
                        requested = target[side]["gripper"]
                        follower = feedback[side]["gripper"]
                        # Do not mistake first touch for a stable grasp.  The
                        # successful demonstration closes the bottle hand to
                        # ~30 and the cap hand to ~19.7 before latching.
                        still_reaching_grasp = requested < follower and follower > minimum_grasp[side]
                        opening = requested >= follower
                        if still_reaching_grasp or opening:
                            # Stay close to feedback during gross motion.  A
                            # dedicated pulsegrip command safely adds force at
                            # verified contact points without sustained stall.
                            issued_grip[side] = max(
                                follower - 2.0,
                                min(follower + 2.0, requested),
                            )
                            target[side]["gripper"] = issued_grip[side]
                        else:
                            decision = grip_guards[side].update(
                                leader=requested,
                                desired=requested,
                                follower=follower,
                            )
                            target[side]["gripper"] = decision.target
                            issued_grip[side] = decision.target
                            if decision.event:
                                print(
                                    f"GRIPPER {side} {decision.event} at "
                                    f"{follower:.2f} frame={frame}",
                                    flush=True,
                                )
                    write_observed_goals(target)
                    current_t = float(samples[frame].get("t", previous_t + 0.09))
                    delay = max(0.015, min(0.20, (current_t - previous_t) / speed))
                    time.sleep(delay)
                    previous_t = current_t
                actual = hardware.read_followers()
                for side in SIDES:
                    holds.latch(side, target[side]["gripper"], actual[side]["gripper"])
                print(f"REPLAY {first}:{last} POSE " + json.dumps(actual, ensure_ascii=False), flush=True)
                save_snapshot(f"replay_{first}_{last}")
            elif command == "forcegrip" and len(parts) == 4:
                side, value, seconds = parts[1], float(parts[2]), float(parts[3])
                if side not in SIDES or not 0.0 <= value <= 100.0:
                    raise ValueError(f"invalid forcegrip target: {side} {value}")
                if side in holds.compression_preloads and value > holds.targets[side]+2:
                    restore_strength(side)
                start = hardware.read_followers()
                target = target_pose()
                hz = 10.0
                steps = max(2, int(round(max(0.2, seconds) * hz)))
                initial = start[side]["gripper"]
                for index in range(1, steps + 1):
                    alpha = index / steps
                    target[side]["gripper"] = initial + alpha * (value - initial)
                    write_observed_goals(target)
                    time.sleep(1.0 / hz)
                actual = hardware.read_followers()
                holds.latch(side, value, actual[side]["gripper"])
                write_observed_goals(target_pose())
                print(
                    f"FORCEGRIP {side} requested={value:.2f} actual="
                    f"{actual[side]['gripper']:.2f}",
                    flush=True,
                )
                save_snapshot(f"forcegrip_{side}")
            elif command == "squeeze_bottle" and parts == ["squeeze_bottle", "left"]:
                from compliant_bottle_grip import execute_bottle_squeeze
                side = "left"
                bus = hardware.pairs[side][1]
                check_live_cameras()
                position = hardware.read_followers()[side]["gripper"]
                prior_limit = int(bus.read("Torque_Limit", "gripper", normalize=False))
                try:
                    if side in strength_restore or side in holds.compression_preloads:
                        raise ValueError("Already squeezed: release and inspect before a new squeeze")
                    if prior_limit != 300:
                        raise ValueError("Bottle squeeze requires the expected 300 raw starting limit")
                    def squeeze_frame_age():
                        frames, _ = cameras.snapshots_partial(max_age_s=.6)
                        if not {"front", "left_wrist"} <= set(frames):
                            raise ValueError("Required camera observation unavailable")
                        return max(time.monotonic()-f.captured_monotonic for f in frames.values())
                    def squeeze_write(target):
                        goal = target_pose()
                        goal[side]["gripper"] = target
                        write_observed_goals(goal)
                    strength_restore[side] = prior_limit
                    decision, measured = execute_bottle_squeeze(bus,
                        position_reader=lambda:hardware.read_followers()[side]["gripper"],
                        prior_target=holds.targets.get(side,position), live_frame_age=squeeze_frame_age,
                        write_target=squeeze_write,
                        emit=lambda record:print("BOTTLE_SQUEEZE "+json.dumps(record),flush=True))
                    holds.latch_compression(side, min(decision.target,measured), measured, decision.preload)
                    grip_guards[side] = ContactAwareGripper(**{**grip_config,
                        "preload":decision.preload,"max_command_gap":decision.preload})
                    # The higher RAM limit is a short deformation pulse, not an
                    # indefinite force increase while stdin is idle. Keep the
                    # compressed position target, restore the original limit.
                    strength_restore.pop(side)
                    write_observed_goals(target_pose())
                    telemetry()
                    save_snapshot("squeeze_requires_lift_check")
                except ValueError as exc:
                    # Expected rejection does not release a possibly held bottle.
                    # Revert to bounded contact hold and let the operator place it.
                    if side in strength_restore:
                        measured = hardware.read_followers()[side]["gripper"]
                        restore_strength(side)
                        holds.latch(side, measured-1.5, measured)
                        frames, _ = cameras.snapshots_partial(max_age_s=.6)
                        if "front" in frames and "left_wrist" in frames:
                            write_observed_goals(target_pose())
                    print(f"BOTTLE_SQUEEZE_REJECTED: {exc}; inspect and place before retry",flush=True)
            elif command == "pulsegrip" and len(parts) == 5:
                side = parts[1]
                value, step, max_pulses = float(parts[2]), float(parts[3]), int(parts[4])
                if side not in SIDES or not 0.0 <= value <= 100.0 or step <= 0 or max_pulses < 1:
                    raise ValueError(f"invalid pulsegrip: {' '.join(parts[1:])}")
                if side in set(strength_restore) | set(holds.compression_preloads) and value > holds.targets[side]+2:
                    restore_strength(side)
                stationary_pulses = 0
                for pulse in range(1, max_pulses + 1):
                    actual = hardware.read_followers()
                    position = actual[side]["gripper"]
                    if abs(position - value) <= 0.6:
                        break
                    direction = 1.0 if value > position else -1.0
                    pulse_target = position + direction * min(step, abs(value - position))
                    goal = target_pose()
                    goal[side]["gripper"] = pulse_target
                    write_observed_goals(goal)
                    time.sleep(0.22)
                    settled = hardware.read_followers()
                    hold_position = settled[side]["gripper"]
                    holds.latch(side, value, hold_position)
                    write_observed_goals(target_pose())
                    time.sleep(0.18)
                    print(
                        f"PULSEGRIP {side} pulse={pulse} requested={pulse_target:.2f} "
                        f"actual={hold_position:.2f}",
                        flush=True,
                    )
                    stationary_pulses = stationary_pulses + 1 if abs(hold_position - position) < .2 else 0
                    if stationary_pulses >= 3:
                        print(f"CONTACT_CANDIDATE {side}: visual lift verification still required", flush=True)
                        break
                actual = hardware.read_followers()
                print(
                    f"PULSEGRIP_DONE {side} target={value:.2f} "
                    f"actual={actual[side]['gripper']:.2f}",
                    flush=True,
                )
                save_snapshot(f"pulsegrip_{side}")
            elif command == "home" and len(parts) == 2:
                move(validate_pose(samples[-1]["follower_goal"]), float(parts[1]))
                holds.targets.clear()
            elif command == "success" and args.transactional:
                outcome = "success"
                print("ATTEMPT_OUTCOME success", flush=True)
                break
            elif command == "failure" and args.transactional:
                outcome = "failure"
                print("ATTEMPT_OUTCOME failure", flush=True)
                break
            elif command == "quit":
                print("BYE", flush=True)
                break
            else:
                print(f"ERROR unknown command: {raw.strip()}", flush=True)
    finally:
        # Verify every motor before closing the bus; close() suppresses errors.
        shutdown_errors = []
        for side, (_, bus) in hardware.pairs.items():
            if not bus.is_connected:
                continue
            states = {}
            for joint in JOINTS:
                try:
                    bus.disable_torque(joint, num_retry=5)
                    states[joint] = int(bus.read("Torque_Enable", joint, normalize=False, num_retry=5))
                    if states[joint] != 0:
                        shutdown_errors.append(f"{side}/{joint}: torque still enabled")
                except Exception as exc:
                    shutdown_errors.append(f"{side}/{joint}: {exc}")
            print("TORQUE_OFF_READBACK " + json.dumps({side: states}), flush=True)
            if side in strength_restore:
                try:
                    restore_strength(side)
                except Exception as exc:
                    shutdown_errors.append(f"{side}/restore output limit: {exc}")
        hardware.close()
        for monitor in wrist_monitors.values():
            monitor.stop()
        if shutdown_errors:
            print("CRITICAL_SHUTDOWN " + json.dumps(shutdown_errors), flush=True)
        print("RECORDING " + json.dumps(recorder.stop(), ensure_ascii=False), flush=True)
        cameras.stop()
        if args.transactional:
            retained = finalize_transactional_attempt(run, timestamp, outcome)
            if retained is None:
                print("ATTEMPT_DISCARDED", flush=True)
            else:
                print(f"ATTEMPT_COMMITTED {retained}", flush=True)


if __name__ == "__main__":
    main()
