import unittest
from tape_verified_stop import JOINTS,disable_and_verify,close_followers,StopNotVerified


class FakeBus:
    def __init__(self):
        self.is_connected=True;self.torque={j:1 for j in JOINTS};self.calls=[]
        self.fail_disable=set();self.fail_read=set();self.stuck=set();self.fail_disconnect=False
    def disable_torque(self,joint,**kw):
        self.calls.append(('disable',joint))
        if joint in self.fail_disable:raise IOError('Injected bus fault')
        if joint not in self.stuck:self.torque[joint]=0
    def read(self,register,joint,**kw):
        self.calls.append(('read',joint))
        if joint in self.fail_read:raise IOError('Injected read timeout')
        return self.torque[joint]
    def write(self,register,joint,value,**kw):
        assert register=='Torque_Enable' and value==0
        self.disable_torque(joint,**kw)
    def disconnect(self,disable_torque):
        self.calls.append(('disconnect',disable_torque))
        if self.fail_disconnect:raise IOError('Injected disconnect fault')
        self.is_connected=False


class StopTests(unittest.TestCase):
    def pair(self):return {'left':FakeBus(),'right':FakeBus()}
    def test_every_joint_stopped_and_read_back(self):
        b=self.pair();r=close_followers(b,torque_enable_attempted=True)
        self.assertTrue(r['all_torque_off_verified'])
        for bus in b.values():
            self.assertEqual(len([x for x in bus.calls if x[0]=='disable']),6)
            self.assertEqual(len([x for x in bus.calls if x[0]=='read']),12)
            self.assertFalse(bus.is_connected)
    def test_one_fault_does_not_skip_other_joints_or_other_arm(self):
        b=self.pair();b['left'].fail_disable.add('gripper')
        with self.assertRaises(StopNotVerified) as raised:close_followers(b,torque_enable_attempted=True)
        self.assertTrue(raised.exception.report['physical_stop_required'])
        self.assertTrue(all(v==0 for v in b['right'].torque.values()))
        self.assertEqual(len([x for x in b['left'].calls if x[0]=='disable']),8)
    def test_silent_write_failure_detected_by_readback(self):
        b=self.pair();b['right'].stuck.add('elbow_flex')
        self.assertFalse(disable_and_verify(b)['all_torque_off_verified'])
    def test_unknown_readback_is_not_success(self):
        b=self.pair();b['left'].fail_read.add('gripper')
        self.assertTrue(disable_and_verify(b)['physical_stop_required'])
    def test_missing_arm_is_not_success(self):
        self.assertTrue(disable_and_verify({'left':FakeBus()})['physical_stop_required'])
    def test_readonly_close_sends_no_writes(self):
        b=self.pair();close_followers(b,torque_enable_attempted=False)
        self.assertTrue(all(bus.calls==[('disconnect',False)] for bus in b.values()))
    def test_disconnect_error_does_not_skip_other_arm(self):
        b=self.pair();b['left'].fail_disconnect=True
        with self.assertRaises(RuntimeError):close_followers(b,torque_enable_attempted=True)
        self.assertFalse(b['right'].is_connected)


if __name__=='__main__':unittest.main()
