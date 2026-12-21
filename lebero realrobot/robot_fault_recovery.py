"""Independent read-only recovery: PING/READ only, never enables motion."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import time

from robot_motion_interlock import FAULT


def validate_round(rows):
    expected = {(side, motor) for side in ('left', 'right') for motor in range(1, 7)}
    if len(rows) != 12 or {(r['side'], r['id']) for r in rows} != expected:
        raise RuntimeError('Expected all 12 follower motors')
    if any(r['model'] != 777 or r['ping_status'] != 0 or r['ping_error'] != 0
           or r['read_status'] != 0 or r['read_error'] != 0 or r['torque'] != 0 for r in rows):
        raise RuntimeError('Torque-off verification failed; fault remains locked')


def archive_verified_fault(fault, original, rounds, audit_dir):
    if len(rounds) != 2:
        raise RuntimeError('Two independent read rounds required')
    for rows in rounds:
        validate_round(rows)
    if fault.read_bytes() != original:
        raise RuntimeError('Fault changed during recovery; not cleared')
    audit_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    evidence = audit_dir / f'recovery_{stamp}.json'
    with evidence.open('x', encoding='utf-8') as handle:
        json.dump({'read_only': True, 'rounds': rounds,
                   'meaning': 'All follower torque registers read zero twice; no motion authorized.'}, handle, indent=2)
    archived = audit_dir / f'fault_{stamp}.json'
    # Caller still holds BOTH exclusive serial handles, preventing competing
    # motor owners until verification and archival are complete.
    fault.rename(archived)
    return {'unlocked': True, 'archive': str(archived), 'evidence': str(evidence)}


def recover(config_path, fault=FAULT):
    import serial
    from serial.tools import list_ports
    import scservo_sdk as sdk
    fault = Path(fault)
    if not fault.exists():
        return {'unlocked': False, 'message': 'No active fault; no hardware accessed'}
    original = fault.read_bytes()
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    devices = {p.device: p.serial_number for p in list_ports.comports()}
    names = [config['follower_' + side] for side in ('left', 'right')]
    if len(set(names)) != 2:
        raise RuntimeError('Follower ports must be distinct')
    for side, name in zip(('left', 'right'), names):
        expected = config.get('serial_numbers', {}).get('follower_' + side)
        if not expected or devices.get(name) != expected:
            raise RuntimeError(f'{name}: USB identity mismatch; lock retained')
    with ExitStack() as stack:
        ports = {}
        for side, name in zip(('left', 'right'), names):
            connection = serial.Serial(port=None, baudrate=1_000_000, timeout=0, write_timeout=1)
            stack.callback(connection.close)
            connection.dtr = connection.rts = False
            connection.port = name
            connection.open()  # Exclusive Windows open; fail if another owner exists.
            port = sdk.PortHandler(name)
            port.ser, port.is_open, port.baudrate = connection, True, 1_000_000
            port.tx_time_per_byte = .01
            ports[side] = port
        packet = sdk.PacketHandler(0)
        rounds = []
        for _ in range(2):
            rows = []
            for side, port in ports.items():
                for motor in range(1, 7):
                    model, status, error = packet.ping(port, motor)
                    torque, read_status, read_error = packet.read1ByteTxRx(port, motor, 40)
                    rows.append(dict(side=side, id=motor, model=model, ping_status=status,
                                     ping_error=error, torque=torque,
                                     read_status=read_status, read_error=read_error))
            validate_round(rows)
            rounds.append(rows)
            time.sleep(.05)
        return archive_verified_fault(fault, original, rounds, fault.parent / 'probe_output' / 'fault_recovery')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(recover(args.config), ensure_ascii=True))
    except Exception as exc:
        print(json.dumps({'unlocked': False, 'error': str(exc)}, ensure_ascii=True))
        raise SystemExit(1)
