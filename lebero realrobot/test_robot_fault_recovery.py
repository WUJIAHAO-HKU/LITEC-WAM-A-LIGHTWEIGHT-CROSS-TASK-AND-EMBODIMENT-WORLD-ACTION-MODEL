import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from robot_fault_recovery import recover, validate_round, archive_verified_fault


def rows():
    return [dict(side=s, id=i, model=777, ping_status=0, ping_error=0,
                 torque=0, read_status=0, read_error=0)
            for s in ('left', 'right') for i in range(1, 7)]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fault = self.root / 'fault.json'
        self.original = b'{"reason":"unverified_stop"}'
        self.fault.write_bytes(self.original)

    def test_bad_or_missing_motor_rejected(self):
        for key, value in [('torque', 1), ('torque', None), ('model', 0),
                           ('read_status', -1), ('read_error', 32), ('ping_error', 1)]:
            sample = rows()
            sample[0][key] = value
            with self.assertRaises(RuntimeError):
                validate_round(sample)
        with self.assertRaises(RuntimeError):
            validate_round(rows()[:-1])

    def test_preserves_fault_without_two_valid_rounds(self):
        with self.assertRaises(RuntimeError):
            archive_verified_fault(self.fault, self.original, [rows()], self.root / 'audit')
        self.assertEqual(self.fault.read_bytes(), self.original)

    def test_changed_fault_preserved(self):
        self.fault.write_bytes(b'new fault')
        with self.assertRaises(RuntimeError):
            archive_verified_fault(self.fault, self.original, [rows(), rows()], self.root / 'audit')
        self.assertTrue(self.fault.exists())

    def test_archives_evidence_and_original(self):
        result = archive_verified_fault(self.fault, self.original, [rows(), rows()], self.root / 'audit')
        self.assertFalse(self.fault.exists())
        self.assertEqual(Path(result['archive']).read_bytes(), self.original)
        self.assertEqual(len(json.loads(Path(result['evidence']).read_text())['rounds']), 2)

    def test_recovery_uses_only_reads_while_both_ports_held(self):
        config = self.root / 'config.json'
        config.write_text(json.dumps({'follower_left': 'COM5', 'follower_right': 'COM4',
                          'serial_numbers': {'follower_left': 'left-id', 'follower_right': 'right-id'}}))
        opened = set()
        class Serial:
            def __init__(self, **kwargs): pass
            def open(self): opened.add(self.port)
            def close(self): opened.discard(self.port)
        class Packet:
            def ping(self, port, motor):
                assert opened == {'COM5', 'COM4'}
                return 777, 0, 0
            def read1ByteTxRx(self, port, motor, address):
                assert address == 40
                return 0, 0, 0
        devices = [SimpleNamespace(device='COM5', serial_number='left-id'),
                   SimpleNamespace(device='COM4', serial_number='right-id')]
        with patch('serial.Serial', Serial), patch('serial.tools.list_ports.comports', return_value=devices), \
             patch('scservo_sdk.PacketHandler', return_value=Packet()), \
             patch('scservo_sdk.PortHandler', side_effect=lambda name: SimpleNamespace()):
            result = recover(config, self.fault)
        self.assertTrue(result['unlocked'])
        self.assertFalse(opened)

    def test_no_fault_no_serial_access(self):
        self.fault.unlink()
        with patch('serial.Serial', side_effect=AssertionError('No port access')):
            result = recover(self.root / 'missing-config.json', self.fault)
        self.assertFalse(result['unlocked'])

    def test_ui_recovery_disabled_when_connected(self):
        from pygame_bimanual_recorder import App
        fake = SimpleNamespace(recovery_config=Path('config.json'), recovery_process=None,
                               controller=SimpleNamespace(hardware=SimpleNamespace(connected=True), busy=False))
        self.assertFalse(App._recovery_available(fake))
        fake.controller.hardware.connected = False
        self.assertTrue(App._recovery_available(fake))
        fake.controller.busy = True
        self.assertFalse(App._recovery_available(fake))


if __name__ == '__main__':
    unittest.main()
