"""Sample SO-101 joint ranges without writing any servo register.

Only protocol-0 PING and READ packets are sent. An on-site operator must
support the arm and move one joint at a time within a comfortable range.
Ctrl+C stops early and still saves the collected read-only summary.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import scservo_sdk as sdk
import serial
from serial.tools import list_ports


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def read_ok(packet, port, motor_id, address, width):
    read = packet.read1ByteTxRx if width == 1 else packet.read2ByteTxRx
    value, status, error = read(port, motor_id, address)
    if status != sdk.COMM_SUCCESS or error:
        raise RuntimeError(f"Read failed: motor={motor_id}, address={address}, status={status}, error={error}")
    return value


def capture(args):
    connected = {p.device.casefold(): p for p in list_ports.comports()}
    attached = connected.get(args.port.casefold())
    if attached is None or attached.serial_number != args.serial_number:
        actual = None if attached is None else attached.serial_number
        raise RuntimeError(f"USB identity mismatch: {args.port} expected {args.serial_number}, got {actual}")

    port = sdk.PortHandler(args.port)
    connection = serial.Serial(port=None, baudrate=1_000_000, timeout=0)
    connection.dtr = False
    connection.rts = False
    connection.port = args.port
    connection.open()
    port.ser = connection
    port.is_open = True
    port.baudrate = 1_000_000
    port.tx_time_per_byte = 0.01
    packet = sdk.PacketHandler(0)

    started_utc = datetime.now(timezone.utc).isoformat()
    summary = {
        "port": args.port,
        "serial_number": args.serial_number,
        "started_utc": started_utc,
        "read_only": True,
        "joints": {},
    }
    try:
        for motor_id, joint_name in enumerate(JOINTS, 1):
            model, status, error = packet.ping(port, motor_id)
            if status != sdk.COMM_SUCCESS or error or model != 777:
                raise RuntimeError(f"Motor {motor_id} PING/model mismatch: model={model}, status={status}, error={error}")
            torque = read_ok(packet, port, motor_id, 40, 1)
            if torque != 0:
                raise RuntimeError(f"Motor {motor_id} torque is enabled; refuse manual range audit")
            summary["joints"][joint_name] = {
                "id": motor_id,
                "first_raw": None,
                "last_raw": None,
                "min_raw": None,
                "max_raw": None,
                "max_adjacent_step": 0,
                "wrap_jumps": 0,
            }
        print(f"READ ONLY: {args.port}; six motors readable, all torque disabled.", flush=True)
        print("Support the arm. Move only the prompted joints gently; never force a mechanical stop.", flush=True)

        started = time.monotonic()
        next_status = started + 5
        next_torque_check = started + 2
        samples = 0
        stopped_early = False
        try:
            while time.monotonic() - started < args.duration:
                for motor_id, joint_name in enumerate(JOINTS, 1):
                    raw = read_ok(packet, port, motor_id, 56, 2)
                    row = summary["joints"][joint_name]
                    previous = row["last_raw"]
                    if previous is not None:
                        step = abs(raw - previous)
                        row["max_adjacent_step"] = max(row["max_adjacent_step"], step)
                        if step > 2048:
                            row["wrap_jumps"] += 1
                    if row["first_raw"] is None:
                        row["first_raw"] = raw
                    row["last_raw"] = raw
                    row["min_raw"] = raw if row["min_raw"] is None else min(row["min_raw"], raw)
                    row["max_raw"] = raw if row["max_raw"] is None else max(row["max_raw"], raw)
                samples += 1
                now = time.monotonic()
                if now >= next_torque_check:
                    for motor_id in range(1, 7):
                        if read_ok(packet, port, motor_id, 40, 1) != 0:
                            raise RuntimeError(f"Motor {motor_id} torque became enabled; stopping")
                    next_torque_check = now + 2
                if now >= next_status:
                    spans = ", ".join(
                        f"{name}={row['min_raw']}..{row['max_raw']}"
                        for name, row in summary["joints"].items()
                    )
                    print(f"{now - started:.0f}s, {samples} samples: {spans}", flush=True)
                    next_status = now + 5
                time.sleep(args.interval)
        except KeyboardInterrupt:
            stopped_early = True

        summary["samples"] = samples
        summary["duration_s"] = round(time.monotonic() - started, 2)
        summary["stopped_early"] = stopped_early
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved read-only audit to {args.output}", flush=True)
        for name, row in summary["joints"].items():
            print(f"{name}: {row['min_raw']}..{row['max_raw']}, wrap_jumps={row['wrap_jumps']}", flush=True)
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--serial-number", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args()
    if not 1 <= args.duration <= 300 or not 0.02 <= args.interval <= 1:
        parser.error("duration must be 1..300 s and interval 0.02..1 s")
    capture(args)


if __name__ == "__main__":
    main()
