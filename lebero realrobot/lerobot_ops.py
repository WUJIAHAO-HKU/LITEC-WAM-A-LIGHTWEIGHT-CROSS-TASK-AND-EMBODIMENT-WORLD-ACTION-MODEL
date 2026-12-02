"""Guarded LeRobot 0.3.4 bimanual SO-101 calibration, recording, and evaluation.

Commands are printed only by default. Hardware-affecting commands require
--execute and an explicit on-site safety confirmation.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROLES = ("leader_left", "leader_right", "follower_left", "follower_right")
CAMERAS = ("left_wrist", "right_wrist", "front")


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    ports = [str(config.get(role, "")).strip() for role in ROLES]
    nonempty = [port for port in ports if port]
    if len(nonempty) != len(set(nonempty)):
        raise ValueError("One serial port is assigned to multiple roles")
    for key in ("leader_id", "follower_id"):
        if not config.get(key):
            raise ValueError(f"Missing {key}")
    step = float(config.get("max_relative_target", 0.5))
    if not math.isfinite(step) or step <= 0 or step > 5:
        raise ValueError("max_relative_target must be in (0, 5]")
    teleop_fps = int(config.get("teleop_fps", 5))
    teleop_time_s = float(config.get("teleop_time_s", 2.0))
    pose_gap = float(config.get("max_initial_pose_gap", 15.0))
    if not (1 <= teleop_fps <= 30 and math.isfinite(teleop_time_s) and 0 < teleop_time_s <= 30):
        raise ValueError("teleop_fps must be 1..30 and teleop_time_s must be in (0, 30]")
    if not math.isfinite(pose_gap) or not 0 < pose_gap <= 20:
        raise ValueError("max_initial_pose_gap must be in (0, 20]")
    return config


def require_ports(config: dict, roles: tuple[str, ...]) -> None:
    missing = [role for role in roles if not config.get(role)]
    if missing:
        raise ValueError(f"Assign physical COM/tty ports in config before proceeding: {missing}")


def camera_spec(config: dict) -> str:
    if config.get("cameras_qualified") is not True:
        raise ValueError("Camera views are not visually qualified for capture/evaluation")
    assignments = config.get("cameras", {})
    missing = [name for name in CAMERAS if assignments.get(name) is None]
    if missing:
        raise ValueError(f"Identify all three external cameras before proceeding: {missing}")
    indices = [assignments[name] for name in CAMERAS]
    if any(not isinstance(index, int) or index < 0 for index in indices):
        raise ValueError("Camera indices must be nonnegative integers")
    if len(set(indices)) != 3:
        raise ValueError("The three camera roles need distinct indices")
    width, height, fps = (int(config[key]) for key in ("width", "height", "fps"))
    if not (160 <= width <= 1920 and 120 <= height <= 1080 and 1 <= fps <= 60):
        raise ValueError("Camera resolution or FPS outside supported safety range")
    return json.dumps(
        {
            name: {
                "type": "opencv",
                "index_or_path": assignments[name],
                "width": width,
                "height": height,
                "fps": fps,
            }
            for name in CAMERAS
        },
        separators=(",", ":"),
    )


def follower_args(config: dict, with_cameras: bool) -> list[str]:
    require_ports(config, ("follower_left", "follower_right"))
    args = [
        "--robot.type=bi_so101_follower",
        f"--robot.left_arm_port={config['follower_left']}",
        f"--robot.right_arm_port={config['follower_right']}",
        f"--robot.id={config['follower_id']}",
        f"--robot.left_arm_max_relative_target={config['max_relative_target']}",
        f"--robot.right_arm_max_relative_target={config['max_relative_target']}",
    ]
    if with_cameras:
        args.append(f"--robot.cameras={camera_spec(config)}")
    return args


def leader_args(config: dict) -> list[str]:
    require_ports(config, ("leader_left", "leader_right"))
    return [
        "--teleop.type=bi_so101_leader",
        f"--teleop.left_arm_port={config['leader_left']}",
        f"--teleop.right_arm_port={config['leader_right']}",
        f"--teleop.id={config['leader_id']}",
    ]


def build_command(config: dict, args: argparse.Namespace) -> list[str]:
    base = [sys.executable, "-m"]
    if args.mode == "calibrate-one":
        if not args.role:
            raise ValueError("--role is required for calibrate-one")
        if not args.backup or not args.backup.is_file():
            raise ValueError("--backup must be an existing pre-calibration JSON for calibrate-one")
        require_ports(config, (args.role,))
        side = args.role.rsplit("_", 1)[1]
        id_prefix = config["leader_id"] if args.role.startswith("leader_") else config["follower_id"]
        return [
            sys.executable,
            str(Path(__file__).with_name("manual_calibrate_one.py")),
            "--role", args.role,
            "--port", config[args.role],
            "--id", f"{id_prefix}_{side}",
            "--serial-number", config["serial_numbers"][args.role],
            "--backup", str(args.backup),
        ]
    if args.mode == "relative-joint-test":
        if args.side not in ("left", "right") or args.joint != "gripper":
            raise ValueError("First relative-joint-test is restricted to --side left|right --joint gripper")
        return [
            sys.executable,
            str(Path(__file__).with_name("safe_relative_joint.py")),
            "--config", str(args.config),
            "--side", args.side,
            "--joint", args.joint,
        ]
    if args.mode == "teleop":
        return (
            base
            + ["lerobot.teleoperate"]
            + follower_args(config, args.with_cameras)
            + leader_args(config)
            + [f"--fps={config['teleop_fps']}", f"--teleop_time_s={config['teleop_time_s']}"]
        )
    if args.mode in ("record", "eval"):
        if not args.task or not args.repo_id or args.episodes < 1:
            raise ValueError("--task, --repo-id and --episodes >= 1 are required")
        command = base + ["lerobot.record"] + follower_args(config, True)
        if args.mode == "record":
            command += leader_args(config)
        else:
            if not args.policy or not args.policy.is_dir():
                raise ValueError("--policy must point to an existing SO-101-compatible LeRobot checkpoint")
            command += [f"--policy.path={args.policy}"]
        command += [
            f"--dataset.repo_id={args.repo_id}",
            f"--dataset.single_task={args.task}",
            f"--dataset.num_episodes={args.episodes}",
            "--dataset.push_to_hub=false",
        ]
        return command
    raise ValueError(f"Unknown mode: {args.mode}")


def hardware_preflight(config: dict, args: argparse.Namespace) -> None:
    """Fail closed if a selected arm is unreadable or a needed camera is black."""
    from motor_readonly_probe import inspect_port
    from serial.tools import list_ports

    if args.mode == "calibrate-one":
        roles = (args.role,)
    elif args.mode == "eval":
        roles = ("follower_left", "follower_right")
    else:
        roles = ROLES
    attached_ports = {port.device.casefold(): port for port in list_ports.comports()}
    serial_numbers = config.get("serial_numbers", {})
    require_saved_calibration = args.mode in (
        "calibrate-one", "check-pose", "relative-joint-test", "teleop", "record", "eval"
    )
    samples_by_role = {}
    calibration_by_role = {}
    for role in roles:
        expected_serial = str(serial_numbers.get(role, "")).strip()
        if not expected_serial:
            raise RuntimeError(f"No pinned USB serial number for {role}; physical arm mapping is unverified")
        attached = attached_ports.get(config[role].casefold())
        if attached is None or attached.serial_number != expected_serial:
            actual = None if attached is None else attached.serial_number
            raise RuntimeError(
                f"USB identity mismatch for {role} on {config[role]}: expected {expected_serial}, found {actual}"
            )
        result = inspect_port(config[role], 1_000_000)
        motors = result["motors"]
        if len(motors) != 6 or any(
            motor["communication_status"] != 0 or motor["model_number"] != 777 for motor in motors
        ):
            raise RuntimeError(f"Read-only servo preflight failed for {role} ({config[role]})")
        samples_by_role[role] = motors
        if require_saved_calibration:
            from lerobot.constants import HF_LEROBOT_CALIBRATION

            family = "so101_leader" if role.startswith("leader_") else "so101_follower"
            category = "teleoperators" if role.startswith("leader_") else "robots"
            id_key = "leader_id" if role.startswith("leader_") else "follower_id"
            side = role.removeprefix("leader_").removeprefix("follower_")
            calibration_path = (
                HF_LEROBOT_CALIBRATION / category / family / f"{config[id_key]}_{side}.json"
            )
            if not calibration_path.is_file():
                raise RuntimeError(f"Missing calibration for {role}: {calibration_path}")
            saved = json.loads(calibration_path.read_text(encoding="utf-8"))
            saved_by_id = {int(values["id"]): values for values in saved.values()}
            if set(saved_by_id) != set(range(1, 7)):
                raise RuntimeError(f"Incomplete calibration for {role}: {calibration_path}")
            calibration_by_role[role] = saved_by_id
            for motor in motors:
                expected = saved_by_id[motor["id"]]
                encoded_offset = motor["homing_offset_encoded"]
                decoded_offset = -(encoded_offset & 2047) if encoded_offset & 2048 else encoded_offset
                if (
                    motor["min_position_limit_raw"] != expected["range_min"]
                    or motor["max_position_limit_raw"] != expected["range_max"]
                    or decoded_offset != expected["homing_offset"]
                ):
                    raise RuntimeError(f"Servo EEPROM does not match saved calibration for {role}, motor {motor['id']}")
                raw = motor["present_position_raw"]
                if args.mode in ("eval", "relative-joint-test") and not expected["range_min"] <= raw <= expected["range_max"]:
                    raise RuntimeError(
                        f"Current {role} motor {motor['id']} raw position {raw} is outside saved calibration "
                        f"[{expected['range_min']}, {expected['range_max']}]; do not launch from this pose "
                        "until the calibration range is safely validated or repaired"
                    )
            if any(motor["torque_enabled"] != 0 for motor in motors):
                raise RuntimeError(f"Torque is already enabled on {role}; stop other controllers before proceeding")
        print(f"{role}: six model-777 motors readable on {config[role]}")

    if args.mode in ("check-pose", "teleop", "record"):
        max_gap = float(config["max_initial_pose_gap"])
        joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        unsafe_gaps = []
        outside_ranges = []
        for side in ("left", "right"):
            poses = {}
            for kind in ("leader", "follower"):
                role = f"{kind}_{side}"
                saved = calibration_by_role[role]
                poses[kind] = {}
                for motor in samples_by_role[role]:
                    joint_id = motor["id"]
                    calibration = saved[joint_id]
                    range_min, range_max = calibration["range_min"], calibration["range_max"]
                    raw = motor["present_position_raw"]
                    if range_max <= range_min:
                        raise RuntimeError(f"Invalid calibration range for {role}, {joint_names[joint_id - 1]}")
                    if not range_min <= raw <= range_max:
                        outside_ranges.append(f"{role}/{joint_names[joint_id - 1]} raw {raw} outside [{range_min}, {range_max}]")
                    bounded = min(range_max, max(range_min, raw))
                    normalized = (100 if joint_id == 6 else 200) * (bounded - range_min) / (range_max - range_min)
                    if joint_id != 6:
                        normalized -= 100
                    if calibration["drive_mode"]:
                        normalized = (100 - normalized) if joint_id == 6 else -normalized
                    poses[kind][joint_id] = normalized
            for joint_id, joint_name in enumerate(joint_names, start=1):
                leader = poses["leader"][joint_id]
                follower = poses["follower"][joint_id]
                gap = abs(leader - follower)
                print(f"{side}/{joint_name}: leader={leader:.1f}, follower={follower:.1f}, gap={gap:.1f}")
                if gap > max_gap:
                    unsafe_gaps.append(f"{side}/{joint_name}: {gap:.1f}")
        if outside_ranges or unsafe_gaps:
            raise RuntimeError(
                f"Initial pose is not safe for follower motion. Out-of-range: {outside_ranges}; "
                f"gaps above {max_gap}: {unsafe_gaps}"
            )
        print(f"Both leader/follower pairs are within {max_gap} normalized units")

    need_cameras = args.mode in ("record", "eval") or (args.mode == "teleop" and args.with_cameras)
    if not need_cameras:
        return
    import cv2

    for name in CAMERAS:
        index = config["cameras"][name]
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Camera {name} index {index} could not open")
            ok, frame = False, None
            for _ in range(20):
                ok, frame = capture.read()
            if not ok or frame is None or float(frame.mean()) < 15:
                raise RuntimeError(f"Camera {name} index {index} is unreadable or too dark")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            focus_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if focus_score < 250:
                raise RuntimeError(
                    f"Camera {name} index {index} may be out of focus (Laplacian variance {focus_score:.1f} < 250)"
                )
            print(
                f"{name}: live frame from index {index}, mean brightness {float(frame.mean()):.1f}, "
                f"focus score {focus_score:.1f}"
            )
        finally:
            capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-pose", "calibrate-one", "relative-joint-test", "teleop", "record", "eval"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--role", choices=ROLES, help="One physical arm for calibrate-one")
    parser.add_argument("--side", choices=("left", "right"), help="Arm pair for relative-joint-test")
    parser.add_argument("--joint", choices=("gripper",), help="Joint for first relative-joint-test")
    parser.add_argument("--backup", type=Path, help="Preserved calibration JSON for calibrate-one")
    parser.add_argument("--with-cameras", action="store_true", help="Use all 3 cameras during teleoperation")
    parser.add_argument("--task")
    parser.add_argument("--repo-id")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--execute", action="store_true", help="Actually run a hardware-affecting command")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.mode == "check-pose":
            try:
                hardware_preflight(config, args)
            except Exception as exc:
                raise SystemExit(f"READ-ONLY pose check failed; no motor command was sent: {exc}") from exc
            print("READ-ONLY pose check passed. No motor command was sent.")
            return
        command = build_command(config, args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))

    print("Command:", subprocess.list2cmdline(command), flush=True)
    if not args.execute:
        print("PLAN ONLY. No hardware command was run. Add --execute only after the SOP gates pass.")
        return
    try:
        hardware_preflight(config, args)
    except Exception as exc:
        raise SystemExit(f"Hardware preflight failed; no motion/calibration command ran: {exc}") from exc
    print("WARNING: This command may release torque, write calibration, or move follower arms.")
    print("An on-site operator must support both follower arms, clear the work area, and know how to cut 12V power.")
    confirmation = input("Type EXACTLY 'I CONFIRM CLEAR ROBOT WORKSPACE' to continue: ")
    if confirmation != "I CONFIRM CLEAR ROBOT WORKSPACE":
        raise SystemExit("Cancelled; hardware command not run")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
