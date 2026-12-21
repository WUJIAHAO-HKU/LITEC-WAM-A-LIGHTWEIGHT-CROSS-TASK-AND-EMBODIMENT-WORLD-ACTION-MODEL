"""Calibrate one SO-101 arm without the follower connect() torque-enable pulse.

Uses the bundled LeRobot 0.3.4 calibration method after connecting only its
motor bus. There is no automatic goal-position write or commanded motion.
Run through the guarded lerobot_ops.py calibrate-one launcher, not directly.
"""

import argparse
import copy
import shutil
import sys
from pathlib import Path

from serial.tools import list_ports

from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("leader_left", "leader_right", "follower_left", "follower_right"))
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--serial-number", required=True)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()

    attached = {p.device.casefold(): p for p in list_ports.comports()}.get(args.port.casefold())
    if attached is None or attached.serial_number != args.serial_number:
        actual = None if attached is None else attached.serial_number
        parser.error(f"USB serial mismatch: expected {args.serial_number}, got {actual}")
    if args.role.startswith("leader_"):
        device = SO101Leader(SO101LeaderConfig(port=args.port, id=args.id))
    else:
        device = SO101Follower(SO101FollowerConfig(port=args.port, id=args.id, cameras={}))

    calibration_file = Path(device.calibration_fpath)
    if not calibration_file.is_file() or not args.backup.is_file():
        parser.error("Existing calibration and separate pre-calibration backup are both required")
    if calibration_file.read_bytes() != args.backup.read_bytes():
        parser.error("Backup does not match the current calibration file; stop and investigate")

    bus = device.bus
    bus.connect()  # Unlike device.connect(), this does not call follower.configure()/enable_torque().
    old_calibration = copy.deepcopy(device.calibration)
    changed = False
    try:
        if not bus.is_calibrated:
            raise RuntimeError("Saved calibration and motor EEPROM differ before starting")
        torque = {motor: bus.read("Torque_Enable", motor, normalize=False) for motor in bus.motors}
        if any(value != 0 for value in torque.values()):
            raise RuntimeError(f"Torque must be disabled before manual calibration: {torque}")
        print(f"{args.role} {args.port}: EEPROM/file match, six motors torque off.", flush=True)
        print("No goal position will be sent. Support the arm at every step.", flush=True)

        # The bundled implementation asks whether to replace the saved calibration,
        # then requests a physical midpoint and a manual full safe-range sweep.
        changed = True
        device.calibrate()
        if not bus.is_calibrated:
            raise RuntimeError("Calibration file and motor EEPROM do not agree after writing")
        after_torque = {motor: bus.read("Torque_Enable", motor, normalize=False) for motor in bus.motors}
        if any(value != 0 for value in after_torque.values()):
            raise RuntimeError(f"Torque unexpectedly enabled after calibration: {after_torque}")
        positions = bus.sync_read("Present_Position", normalize=False)
        for motor, raw in positions.items():
            cal = device.calibration[motor]
            if not cal.range_min <= raw <= cal.range_max:
                raise RuntimeError(
                    f"Current {motor} raw {raw} outside new calibration [{cal.range_min}, {cal.range_max}]"
                )
        print(f"{args.role}: calibration saved, EEPROM verified, all torque off.", flush=True)
    except BaseException:
        if changed:
            try:
                bus.disable_torque()
                bus.write_calibration(old_calibration)
                shutil.copyfile(args.backup, calibration_file)
                print("Interrupted/failed: previous calibration restored to EEPROM and file.", file=sys.stderr, flush=True)
            except Exception as restore_error:
                print(
                    f"CRITICAL: could not fully restore prior calibration: {restore_error}. "
                    "Do not enable torque; inspect EEPROM and backup manually.",
                    file=sys.stderr,
                    flush=True,
                )
        raise
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
