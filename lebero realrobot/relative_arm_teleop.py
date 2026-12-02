"""One-side or bimanual SO-101 direct relative-start teleoperation.

Startup goals are seeded at the follower's actual pose before torque is enabled.
Each later goal directly follows leader displacement within the calibrated
joint range; no artificial excursion, speed-ramp or tracking-error cap.  The
gripper alone uses a contact latch to stop command windup against hard objects.
Use --side left, right, or both. Keep follower workspaces clear.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

from contact_aware_gripper import (
    ContactAwareGripper,
    configure_haptic,
    engage_haptic,
    release_haptic,
    restore_haptic_limit,
)
from safe_relative_joint import JOINTS, assert_unchanged_ports, check_bus, clamp
from direct_goal_execution import write_side_goals


DURATION_SECONDS = 10000
RAW_CALIBRATION_TOLERANCE = 8
GRIPPER = "gripper"


def next_command(joint: str, leader_delta: float, follower_start: float) -> float:
    physical_low, physical_high = (0.0, 100.0) if joint == "gripper" else (-100.0, 100.0)
    return clamp(follower_start + leader_delta, physical_low, physical_high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right", "both"), required=True)
    parser.add_argument("--execute", action="store_true")
    haptic = parser.add_mutually_exclusive_group()
    haptic.add_argument(
        "--haptic-feedback",
        dest="haptic_feedback",
        action="store_true",
        help="Enable low-torque force feedback (default; retained for compatibility).",
    )
    haptic.add_argument(
        "--no-haptic-feedback",
        dest="haptic_feedback",
        action="store_false",
        help="Disable leader-gripper force feedback while keeping the follower clutch.",
    )
    parser.set_defaults(haptic_feedback=True)
    parser.add_argument("--haptic-torque-limit", type=int, default=100, help="Raw limit; 100 is about 10%.")
    parser.add_argument("--contact-gap", type=float, default=2.0)
    parser.add_argument("--contact-motion-epsilon", type=float, default=0.25)
    parser.add_argument("--contact-cycles", type=int, default=4)
    parser.add_argument("--contact-preload", type=float, default=0.5)
    parser.add_argument("--release-travel", type=float, default=2.0)
    args = parser.parse_args()
    if not 1 <= args.haptic_torque_limit <= 250:
        parser.error("--haptic-torque-limit must be in [1, 250]")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sides = ("left", "right") if args.side == "both" else (args.side,)
    if not args.execute:
        print(
            f"PLAN ONLY: {', '.join(sides)}; contact clutch=on; "
            f"leader haptic={'on' if args.haptic_feedback else 'off'}. Add --execute for physical motion."
        )
        return
    pairs = {}
    for side in sides:
        assert_unchanged_ports(config, side)
        leader = SO101Leader(SO101LeaderConfig(port=config[f"leader_{side}"], id=f"{config['leader_id']}_{side}"))
        follower = SO101Follower(
            SO101FollowerConfig(port=config[f"follower_{side}"], id=f"{config['follower_id']}_{side}", cameras={})
        )
        pairs[side] = (leader.bus, follower.bus)
    armed = set()
    haptic_active = set()
    original_haptic_limits = {}
    try:
        for side in sides:
            leader_bus, follower_bus = pairs[side]
            leader_bus.connect()
            follower_bus.connect()  # avoids follower.connect() automatic all-joint torque pulse
            check_bus(leader_bus, f"leader_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
            check_bus(follower_bus, f"follower_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
        print(f"{', '.join(sides)}: preflight passed; enabling followers in 5 seconds.", flush=True)
        time.sleep(5.0)
        leader_start, follower_start = {}, {}
        for side in sides:
            assert_unchanged_ports(config, side)
            leader_bus, follower_bus = pairs[side]
            check_bus(leader_bus, f"leader_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
            check_bus(follower_bus, f"follower_{side}", raw_tolerance=RAW_CALIBRATION_TOLERANCE)
            leader_start[side] = {joint: float(v) for joint, v in leader_bus.sync_read("Present_Position").items()}
            follower_start[side] = {joint: float(v) for joint, v in follower_bus.sync_read("Present_Position").items()}
            if set(leader_start[side]) != set(JOINTS) or set(follower_start[side]) != set(JOINTS):
                raise RuntimeError(f"Incomplete six-joint pose on {side}")
            if args.haptic_feedback:
                original_haptic_limits[side] = configure_haptic(leader_bus, args.haptic_torque_limit)
        for side in sides:
            follower_bus = pairs[side][1]
            for joint in JOINTS:
                follower_bus.write("Goal_Position", joint, follower_start[side][joint])
                seeded = float(follower_bus.read("Goal_Position", joint))
                if not math.isfinite(seeded) or abs(seeded - follower_start[side][joint]) > 0.5:
                    raise RuntimeError(f"No-jump goal seed failed on {side}/{joint}")
        # All goals are current positions, so enabling torque should not command travel.
        for side in sides:
            follower_bus = pairs[side][1]
            for joint in JOINTS:
                follower_bus.enable_torque(joint)
                armed.add(side)
                actual = float(follower_bus.read("Present_Position", joint))
                if not math.isfinite(actual) or abs(actual - follower_start[side][joint]) > 2.0:
                    raise RuntimeError(f"Unexpected movement while arming {side}/{joint}")
        print(
            f"{', '.join(sides)}: ARMED for {DURATION_SECONDS:.0f}s; "
            f"contact-aware gripper clutch ON; leader haptic {'ON' if args.haptic_feedback else 'OFF'}.",
            flush=True,
        )
        gripper_offsets = {
            side: follower_start[side][GRIPPER] - leader_start[side][GRIPPER] for side in sides
        }
        gripper_guards = {
            side: ContactAwareGripper(
                gap_threshold=args.contact_gap,
                motion_epsilon=args.contact_motion_epsilon,
                confirmation_cycles=args.contact_cycles,
                preload=args.contact_preload,
                release_travel=args.release_travel,
            )
            for side in sides
        }
        leader_excursion = {side: {joint: 0.0 for joint in JOINTS} for side in sides}
        follower_excursion = {side: {joint: 0.0 for joint in JOINTS} for side in sides}
        deadline = time.monotonic() + DURATION_SECONDS
        cycle = 0
        while time.monotonic() < deadline:
            goals, summaries = {}, {}
            for side in sides:
                leader_bus, follower_bus = pairs[side]
                leader_now = leader_bus.sync_read("Present_Position")
                follower_now = follower_bus.sync_read("Present_Position")
                goal = {}
                for joint in JOINTS:
                    l_value = float(leader_now[joint])
                    f_value = float(follower_now[joint])
                    if not math.isfinite(l_value) or not math.isfinite(f_value):
                        raise RuntimeError(f"Non-finite encoder value on {side}/{joint}")
                    delta = l_value - leader_start[side][joint]
                    if joint == GRIPPER:
                        desired = clamp(l_value + gripper_offsets[side], 0.0, 100.0)
                        decision = gripper_guards[side].update(
                            leader=l_value,
                            desired=desired,
                            follower=f_value,
                        )
                        goal[joint] = decision.target
                        if decision.event == "contact":
                            print(
                                f"{side}/gripper: CONTACT latched at follower={f_value:.2f}, "
                                f"desired={desired:.2f}; excess close command discarded.",
                                flush=True,
                            )
                            if args.haptic_feedback:
                                engage_haptic(leader_bus, l_value, args.haptic_torque_limit)
                                haptic_active.add(side)
                        elif decision.event in ("released", "contact_lost"):
                            if side in haptic_active:
                                release_haptic(leader_bus)
                                haptic_active.remove(side)
                            print(
                                f"{side}/gripper: {decision.event}; restoring calibrated mapping smoothly.",
                                flush=True,
                            )
                    else:
                        goal[joint] = next_command(joint, delta, follower_start[side][joint])
                    leader_excursion[side][joint] = max(leader_excursion[side][joint], abs(delta))
                    follower_excursion[side][joint] = max(
                        follower_excursion[side][joint], abs(f_value - follower_start[side][joint])
                    )
                goals[side] = goal
                if cycle % 5 == 0:
                    raw = follower_bus.sync_read("Present_Position", normalize=False)
                    for joint in JOINTS:
                        cal = follower_bus.calibration[joint]
                        if not (
                            cal.range_min - RAW_CALIBRATION_TOLERANCE
                            <= raw[joint]
                            <= cal.range_max + RAW_CALIBRATION_TOLERANCE
                        ):
                            raise RuntimeError(f"Follower left calibrated range on {side}/{joint}")
                        if follower_bus.read("Torque_Enable", joint, normalize=False) != 1:
                            raise RuntimeError(f"Unexpected torque loss on {side}/{joint}")
                    summaries[side] = ", ".join(
                        f"{joint}:L{float(leader_now[joint])-leader_start[side][joint]:+.1f}/F"
                        f"{float(follower_now[joint])-follower_start[side][joint]:+.1f}"
                        for joint in JOINTS
                    )
            for side in sides:
                write_side_goals(pairs[side][1], goals[side])
            for side, summary in summaries.items():
                print(f"{side} {summary}", flush=True)
            cycle += 1
            time.sleep(0.1)
        for side in sides:
            print(
                f"{side}: leader excursion {leader_excursion[side]}; follower excursion {follower_excursion[side]}",
                flush=True,
            )
    finally:
        shutdown_errors = []
        for side in reversed(sides):
            leader_bus = pairs[side][0]
            if leader_bus.is_connected and side in original_haptic_limits:
                try:
                    restore_haptic_limit(leader_bus, original_haptic_limits[side])
                    haptic_active.discard(side)
                except Exception as exc:
                    shutdown_errors.append(f"{side} leader haptic restore: {exc}")
        for side in reversed(sides):
            follower_bus = pairs[side][1]
            if follower_bus.is_connected:
                try:
                    follower_bus.disconnect(disable_torque=True)
                except Exception as exc:
                    shutdown_errors.append(f"{side} follower: {exc}")
        for side in reversed(sides):
            leader_bus = pairs[side][0]
            if leader_bus.is_connected:
                try:
                    leader_bus.disconnect(disable_torque=True)
                except Exception as exc:
                    shutdown_errors.append(f"{side} leader: {exc}")
        for side in armed:
            print(f"{side}: follower torque-disable requested at exit.", flush=True)
        if shutdown_errors:
            message = "CRITICAL shutdown errors: " + "; ".join(shutdown_errors)
            print(message, file=sys.stderr, flush=True)
            if sys.exc_info()[0] is None:
                raise RuntimeError(message)


if __name__ == "__main__":
    main()
