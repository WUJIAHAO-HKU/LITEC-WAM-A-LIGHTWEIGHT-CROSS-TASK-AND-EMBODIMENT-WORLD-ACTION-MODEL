"""One-joint, relative-start SO-101 direction check; run only via lerobot_ops.py.

This is a guarded *hardware motion* probe, not a general teleoperation or
evaluation runner. It never commands the other five follower joints.
"""

import argparse
import json
import math
import time
from pathlib import Path

from serial.tools import list_ports

from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MAX_EXCURSION = 6.0  # normalized gripper units, not full travel
MAX_COMMAND_STEP = 0.75
MAX_TRACKING_ERROR = 3.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def bounded_command(
    start: float, leader_delta: float, last_command: float, feedback: float, low: float, high: float
) -> float:
    target = clamp(start + leader_delta, start - MAX_EXCURSION, start + MAX_EXCURSION)
    target = clamp(target, low, high)
    command = clamp(target, last_command - MAX_COMMAND_STEP, last_command + MAX_COMMAND_STEP)
    return clamp(command, feedback - MAX_TRACKING_ERROR, feedback + MAX_TRACKING_ERROR)


def assert_unchanged_ports(config: dict, side: str) -> None:
    attached = {port.device.casefold(): port.serial_number for port in list_ports.comports()}
    for kind in ("leader", "follower"):
        role = f"{kind}_{side}"
        if attached.get(config[role].casefold()) != config["serial_numbers"][role]:
            raise RuntimeError(f"USB identity changed for {role}; aborting")


def check_bus(bus, role: str, *, raw_tolerance: int = 0) -> None:
    if not bus.is_calibrated:
        raise RuntimeError(f"{role}: EEPROM differs from calibration file")
    torque = {joint: bus.read("Torque_Enable", joint, normalize=False) for joint in JOINTS}
    if any(value != 0 for value in torque.values()):
        raise RuntimeError(f"{role}: expected all torque off, got {torque}")
    raw = bus.sync_read("Present_Position", normalize=False)
    for joint, position in raw.items():
        cal = bus.calibration[joint]
        if not cal.range_min - raw_tolerance <= position <= cal.range_max + raw_tolerance:
            raise RuntimeError(
                f"{role}/{joint} raw {position} outside "
                f"[{cal.range_min}, {cal.range_max}] (tolerance={raw_tolerance})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--joint", choices=JOINTS, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    side, joint = args.side, args.joint
    assert_unchanged_ports(config, side)
    leader = SO101Leader(
        SO101LeaderConfig(port=config[f"leader_{side}"], id=f"{config['leader_id']}_{side}")
    )
    follower = SO101Follower(
        SO101FollowerConfig(port=config[f"follower_{side}"], id=f"{config['follower_id']}_{side}", cameras={})
    )
    leader_bus, follower_bus = leader.bus, follower.bus
    enabled = False
    try:
        # Calling follower.connect() would configure and enable all six motors.
        # Bus-only connection keeps all torque off until one selected joint is armed.
        leader_bus.connect()
        follower_bus.connect()
        check_bus(leader_bus, f"leader_{side}")
        check_bus(follower_bus, f"follower_{side}")
        print(f"{side}/{joint}: both buses calibrated; all torque off.", flush=True)
        print("Support the follower. Move ONLY the corresponding leader joint slightly when prompted.", flush=True)
        input("Press ENTER to start the 30-second, at-most-6-unit one-joint test...")

        # Recheck immediately before enabling torque. Seed the target with the
        # follower's *actual current position* to prevent a startup jump.
        check_bus(leader_bus, f"leader_{side}")
        check_bus(follower_bus, f"follower_{side}")
        start_leader = float(leader_bus.sync_read("Present_Position")[joint])
        start_follower = float(follower_bus.sync_read("Present_Position")[joint])
        low, high = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
        follower_bus.write("Goal_Position", joint, start_follower)
        seeded_goal = float(follower_bus.read("Goal_Position", joint))
        if not math.isfinite(seeded_goal) or abs(seeded_goal - start_follower) > 0.5:
            raise RuntimeError(f"Could not seed a no-jump goal: present={start_follower}, goal={seeded_goal}")
        follower_bus.enable_torque(joint)
        enabled = True
        if follower_bus.read("Torque_Enable", joint, normalize=False) != 1:
            raise RuntimeError("Selected joint torque did not enable")
        after_enable = float(follower_bus.read("Present_Position", joint))
        if not math.isfinite(after_enable) or abs(after_enable - start_follower) > 1.0:
            raise RuntimeError(f"Unexpected movement on torque enable: {start_follower} -> {after_enable}")
        print("ACTIVE for 30 seconds: gently move only the selected leader joint; stop at any anomaly.", flush=True)
        deadline = time.monotonic() + 30.0
        last_command = start_follower
        max_leader_delta = 0.0
        max_follower_delta = 0.0
        max_command_delta = 0.0
        sample_index = 0
        while time.monotonic() < deadline:
            leader_now = float(leader_bus.sync_read("Present_Position")[joint])
            follower_now = float(follower_bus.sync_read("Present_Position")[joint])
            if not math.isfinite(leader_now) or not math.isfinite(follower_now):
                raise RuntimeError("Non-finite encoder reading; aborting")
            if sample_index % 5 == 0:
                raw = follower_bus.read("Present_Position", joint, normalize=False)
                cal = follower_bus.calibration[joint]
                if not cal.range_min <= raw <= cal.range_max:
                    raise RuntimeError(f"Follower {joint} left calibrated range: raw={raw}")
                if follower_bus.read("Torque_Enable", joint, normalize=False) != 1:
                    raise RuntimeError("Selected joint torque unexpectedly changed")
            # Ramp relative to the last commanded point, not the encoder. The
            # old encoder-relative 0.5-unit cap never overcame gripper deadband.
            command = bounded_command(
                start_follower, leader_now - start_leader, last_command, follower_now, low, high
            )
            follower_bus.write("Goal_Position", joint, command)
            last_command = command
            max_leader_delta = max(max_leader_delta, abs(leader_now - start_leader))
            max_follower_delta = max(max_follower_delta, abs(follower_now - start_follower))
            max_command_delta = max(max_command_delta, abs(command - start_follower))
            print(
                f"leader_delta={leader_now - start_leader:+.2f} "
                f"follower_delta={follower_now - start_follower:+.2f} command_delta={command - start_follower:+.2f}",
                flush=True,
            )
            sample_index += 1
            time.sleep(0.2)
        if max_leader_delta < 5.0:
            verdict = "INPUT_NOT_EXERCISED"
        elif max_follower_delta < 1.0:
            verdict = "NO_MEASURABLE_FOLLOWER_RESPONSE"
        else:
            verdict = "FOLLOWER_RESPONSE_OBSERVED_REQUIRES_VISUAL_DIRECTION_CHECK"
        print(
            f"Test complete: {verdict}; leader_peak={max_leader_delta:.2f}, "
            f"command_peak={max_command_delta:.2f}, follower_peak={max_follower_delta:.2f}. "
            "Disabling torque.",
            flush=True,
        )
    finally:
        try:
            if follower_bus.is_connected:
                try:
                    if enabled:
                        follower_bus.disable_torque(joint)
                finally:
                    follower_bus.disconnect(disable_torque=True)
        finally:
            if leader_bus.is_connected:
                leader_bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
