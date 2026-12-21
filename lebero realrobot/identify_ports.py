"""Read-only gripper positions to map physical arms to stable COM ports.

With torque off, manually move the named arm's gripper a little and compare
the before/after raw positions. This script sends only READ packets.
"""

import argparse
import json

import scservo_sdk as sdk
import serial


def read_gripper(port_name: str) -> dict:
    connection = serial.Serial(port=None, baudrate=1_000_000, timeout=0)
    connection.dtr = False
    connection.rts = False
    connection.port = port_name
    connection.open()
    port = sdk.PortHandler(port_name)
    port.ser = connection
    port.is_open = True
    port.baudrate = 1_000_000
    port.tx_time_per_byte = 0.01
    try:
        position, status, error = sdk.PacketHandler(0).read2ByteTxRx(port, 6, 56)
        return {"port": port_name, "gripper_raw": position if status == sdk.COMM_SUCCESS else None,
                "status": status, "error": error}
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", nargs="+", help="Explicit COM or /dev/tty ports")
    args = parser.parse_args()
    print(json.dumps([read_gripper(port) for port in args.ports], indent=2))


if __name__ == "__main__":
    main()
