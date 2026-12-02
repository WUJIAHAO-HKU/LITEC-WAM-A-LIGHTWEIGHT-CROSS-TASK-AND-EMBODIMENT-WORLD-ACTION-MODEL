import unittest
from types import SimpleNamespace
import numpy as np
from tape_closed_loop_trial import arm_seeded, check_servo_health, read_pose
from tape_model_control import StopWatchdog
from tape_verified_stop import JOINTS, close_followers
from test_tape_verified_stop import FakeBus


class ArmBus(FakeBus):
    def __init__(self):
        super().__init__()
        self.torque = {j:0 for j in JOINTS}
        self.q = dict(zip(JOINTS, [0.]*5+[50.]))
        self.goal = self.q.copy()
        self.calibration = {j:SimpleNamespace(range_min=0,range_max=4095) for j in JOINTS}
        self.bad_seed = False; self.fail_enable = None; self.limit = 300; self.auto_enable = False

    def sync_read(self, register, normalize=True, **kw):
        if register == 'Torque_Enable': return self.torque.copy()
        if register == 'Goal_Position':
            return {j:v+(1 if self.bad_seed else 0) for j,v in self.goal.items()}
        if register == 'Present_Position':
            return self.q.copy() if normalize else {j:2048 for j in JOINTS}
        raise AssertionError(register)

    def sync_write(self, register, values, **kw):
        self.assert_register(register, 'Goal_Position'); self.goal = values.copy()
        if self.auto_enable:
            self.torque = {j:1 for j in JOINTS}

    @staticmethod
    def assert_register(actual, expected):
        if actual != expected: raise AssertionError(actual)

    def read(self, register, joint, **kw):
        if register == 'Max_Torque_Limit': return 1000
        if register == 'Torque_Limit': return self.limit
        return super().read(register, joint, **kw)

    def write(self, register, joint, value, **kw):
        self.assert_register(register, 'Torque_Limit'); self.limit = value

    def enable_torque(self, joint, **kw):
        if joint == self.fail_enable: raise IOError('Injected partial arm failure')
        self.torque[joint] = 1


class ArmingTests(unittest.TestCase):
    def pair(self):
        buses = {'left':ArmBus(), 'right':ArmBus()}
        return buses, StopWatchdog(buses), np.array(([0.]*5+[50.])*2)

    def test_seed_readback_failure_never_enables(self):
        buses, watch, q = self.pair(); buses['right'].bad_seed = True
        with self.assertRaises(RuntimeError): arm_seeded(buses,q,300,watch)
        self.assertTrue(watch.enable_attempted)
        self.assertTrue(all(v == 0 for b in buses.values() for v in b.torque.values()))
        self.assertTrue(close_followers(buses,torque_enable_attempted=True)['all_torque_off_verified'])

    def test_read_pose_timing_does_not_add_writes_or_change_pose(self):
        buses, watch, q = self.pair()
        timing = {}
        measured = read_pose(buses, False, timing_out=timing)
        np.testing.assert_array_equal(measured,q)
        self.assertEqual(set(timing),{'left','right'})
        for value in timing.values():
            self.assertGreaterEqual(value['read_completed_monotonic'],value['read_started_monotonic'])
            self.assertGreaterEqual(value['host_read_duration_s'],0.)
        self.assertTrue(all(not bus.calls for bus in buses.values()))

    def test_partial_enable_flag_causes_both_arms_verified_stop(self):
        buses, watch, q = self.pair(); buses['right'].fail_enable = 'elbow_flex'
        with self.assertRaises(IOError): arm_seeded(buses,q,300,watch)
        self.assertTrue(watch.enable_attempted)
        result = close_followers(buses, torque_enable_attempted=watch.enable_attempted)
        self.assertTrue(result['all_torque_off_verified'])

    def test_complete_seed_is_current_pose(self):
        buses, watch, q = self.pair(); arm_seeded(buses,q,300,watch)
        self.assertTrue(all(v == 1 for b in buses.values() for v in b.torque.values()))
        self.assertTrue(all(b.goal == b.q for b in buses.values()))
        close_followers(buses, torque_enable_attempted=True)

    def test_position_write_auto_enable_firmware_supported_and_stopped(self):
        buses, watch, q = self.pair()
        for bus in buses.values(): bus.auto_enable = True
        arm_seeded(buses,q,300,watch)
        self.assertTrue(watch.enable_attempted)
        self.assertTrue(all(b.goal == b.q for b in buses.values()))
        self.assertTrue(close_followers(buses,torque_enable_attempted=True)['all_torque_off_verified'])

    def test_auto_enabled_seed_readback_failure_still_stops(self):
        buses, watch, q = self.pair()
        buses['left'].auto_enable = True; buses['right'].bad_seed = True
        with self.assertRaises(RuntimeError): arm_seeded(buses,q,300,watch)
        self.assertTrue(watch.enable_attempted)
        self.assertTrue(close_followers(buses,torque_enable_attempted=True)['all_torque_off_verified'])

    def test_acknowledged_health_reads_do_not_hide_servo_error(self):
        buses, watch, q = self.pair()
        check_servo_health(buses,False)
        buses['right'].fail_read.add('gripper')
        with self.assertRaises(IOError):check_servo_health(buses,False)

    def test_rotating_health_covers_both_grippers_each_tick_and_all_body_axes(self):
        buses, watch, q = self.pair()
        for joint in JOINTS[:5]:check_servo_health(buses,False,joint)
        for bus in buses.values():
            reads=[j for operation,j in bus.calls if operation=='read']
            self.assertEqual(reads.count('gripper'),5)
            for joint in JOINTS[:5]:self.assertEqual(reads.count(joint),1)


if __name__ == '__main__': unittest.main()
