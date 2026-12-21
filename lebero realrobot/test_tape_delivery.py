import unittest
from test_doubles import Double
from tempfile import TemporaryDirectory
from pathlib import Path
from tape_delivery import dispatch_pair
from tape_verified_stop import JOINTS, disable_and_verify
from test_tape_verified_stop import StubBus
from robot_motion_interlock import assert_motion_allowed, latch_stop_failure


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.now=10.;self.buses={s:Double() for s in ('left','right')}
        self.goals={s:dict.fromkeys(JOINTS,0.) for s in self.buses}
        self.events=[]
    def run_pair(self,deadline):
        return dispatch_pair(self.buses,self.goals,deadline=deadline,check=lambda:None,
                             events=self.events,frame=1,contact=dict(left={},right={}),clock=lambda:self.now)
    def test_recorded_nine_ms_budget_sends_neither_arm(self):
        self.assertFalse(self.run_pair(10.009))
        for b in self.buses.values():b.sync_write.assert_not_called()
    def test_sufficient_headroom_delivers_both(self):
        self.assertTrue(self.run_pair(10.1))
        for b in self.buses.values():b.sync_write.assert_called_once()
        self.assertEqual([e['side'] for e in self.events if e['event']=='command_transmitted'],['left','right'])
    def test_delay_after_first_write_stops_without_right(self):
        self.buses['left'].sync_write.side_effect=lambda *a,**k:setattr(self,'now',10.08)
        with self.assertRaisesRegex(RuntimeError,'headroom'):self.run_pair(10.1)
        self.buses['right'].sync_write.assert_not_called()
        self.assertEqual(self.events[-1]['side'],'left')
    def test_write_overrun_stops_even_after_successful_sdk_return(self):
        self.buses['left'].sync_write.side_effect=lambda *a,**k:setattr(self,'now',10.2)
        with self.assertRaisesRegex(RuntimeError,'deadline'):self.run_pair(10.1)
        self.buses['right'].sync_write.assert_not_called()
    def test_invalid_second_arm_never_sends_first(self):
        self.goals['right']['elbow_flex']=101
        with self.assertRaises(ValueError):self.run_pair(10.1)
        self.buses['left'].sync_write.assert_not_called()
    def test_write_exception_retains_partial_attempt(self):
        self.buses['left'].sync_write.side_effect=IOError('USB')
        with self.assertRaises(IOError):self.run_pair(10.1)
        self.assertTrue(self.events[-1]['physical_delivery_unknown'])
        self.buses['right'].sync_write.assert_not_called()
    def test_interlock_persists_and_does_not_auto_clear(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'fault.json';assert_motion_allowed(p)
            latch_stop_failure({'joint':'left/shoulder_pan'},p)
            first=p.read_text()
            latch_stop_failure({'replacement':'not allowed'},p)
            self.assertEqual(p.read_text(),first)
            with self.assertRaisesRegex(RuntimeError,'Motion blocked'):assert_motion_allowed(p)


class StopRecoveryTests(unittest.TestCase):
    def test_retry_can_turn_off_but_does_not_erase_initial_failure(self):
        b={s:StubBus() for s in ('left','right')}
        b['left'].stuck.add('shoulder_pan')
        def retry(register,joint,value,**kw):
            self.assertEqual((register,value),('Torque_Enable',0))
            b['left'].stuck.discard(joint);b['left'].disable_torque(joint)
        b['left'].write=retry
        r=disable_and_verify(b)
        self.assertEqual(r['joints']['left/shoulder_pan']['torque_after'],0)
        self.assertEqual(r['joints']['left/shoulder_pan']['additional_disable_attempts'],1)
        self.assertFalse(r['all_torque_off_verified'])
        self.assertTrue(r['physical_stop_required'])
    def test_permanently_stuck_joint_has_bounded_retry(self):
        b={s:StubBus() for s in ('left','right')};b['left'].stuck.add('shoulder_pan')
        r=disable_and_verify(b)
        e=r['joints']['left/shoulder_pan']
        self.assertEqual(e['additional_disable_attempts'],2)
        self.assertEqual(e['torque_after'],1)
        self.assertTrue(r['physical_stop_required'])
        self.assertTrue(all(v==0 for v in b['right'].torque.values()))


if __name__=='__main__':unittest.main()
