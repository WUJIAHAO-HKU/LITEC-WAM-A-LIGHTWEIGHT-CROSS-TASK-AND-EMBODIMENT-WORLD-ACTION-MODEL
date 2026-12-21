"""Read-only Feetech-protocol motor query for SO-101 controllers.

Only PING and READ register packets are transmitted. No torque, goal position,
EEPROM, calibration or ID writes occur. Requires pyserial and feetech-servo-sdk.
An unrecognized model number is a stop condition for calibration, not a reason
to force the bundled sts3215 configuration.
"""

import argparse
import json

import scservo_sdk as sdk
import serial


def inspect_port(port_name: str, baud: int) -> dict:
    port = sdk.PortHandler(port_name)
    connection = serial.Serial(port=None, baudrate=baud, timeout=0)
    connection.dtr = False
    connection.rts = False
    connection.port = port_name
    connection.open()
    port.ser = connection
    port.is_open = True
    port.baudrate = baud
    port.tx_time_per_byte = (1000.0 / baud) * 10.0
    packet = sdk.PacketHandler(0)
    motors = []
    try:
        for motor_id in range(1, 7):
            model, status, error = packet.ping(port, motor_id)
            row = {"id": motor_id, "model_number": model, "communication_status": status, "error": error}
            if status == sdk.COMM_SUCCESS:
                position, status_position, error_position = packet.read2ByteTxRx(port, motor_id, 56)
                torque, status_torque, error_torque = packet.read1ByteTxRx(port, motor_id, 40)
                row["present_position_raw"] = position if status_position == sdk.COMM_SUCCESS else None
                row["torque_enabled"] = torque if status_torque == sdk.COMM_SUCCESS else None
                row["position_error"] = error_position
                row["torque_error"] = error_torque
                for name, address, width in (
                    ("min_position_limit_raw", 9, 2),
                    ("max_position_limit_raw", 11, 2),
                    ("homing_offset_encoded", 31, 2),
                    ("operating_mode", 33, 1),
                    ("max_temperature_limit", 13, 1),
                    ("present_temperature", 63, 1),
                    ("present_voltage_raw", 62, 1),
                    ("present_current_raw", 69, 2),
                ):
                    read = packet.read2ByteTxRx if width == 2 else packet.read1ByteTxRx
                    value, read_status, read_error = read(port, motor_id, address)
                    row[name] = value if read_status == sdk.COMM_SUCCESS else None
                    row[name + "_error"] = read_error
            motors.append(row)
    finally:
        connection.close()
    return {"port": port_name, "motors": motors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", nargs="+", help="Explicit COM or /dev/tty port names")
    parser.add_argument("--baud", type=int, default=1_000_000)
    args = parser.parse_args()
    results = []
    for port in args.ports:
        try:
            results.append(inspect_port(port, args.baud))
        except Exception as exc:
            results.append({"port": port, "error": str(exc)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
