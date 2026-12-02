import unittest
from compliant_bottle_grip import BottleSqueeze, execute_bottle_squeeze
from bottle_task_control import GripperHolds


class SqueezeTests(unittest.TestCase):
    def update(self, model, now, **changes):
        args=dict(now=now,position=48.,temperature=40,status=0,torque_enabled=1,frame_age=.1)
        args.update(changes)
        return model.update(**args)

    def test_gradual_escalation_bounded_target_and_timeout(self):
        model=BottleSqueeze(48,46.5,500,0.)
        previous=46.5
        for i in range(25):
            item=self.update(model,i*.1)
            self.assertLessEqual(previous-item.target,.30001)
            self.assertGreaterEqual(item.target,44.)
            self.assertLessEqual(item.torque_limit,400)
            previous=item.target
        self.assertTrue(item.done)
        self.assertEqual(item.event,'squeeze_complete_lift_unverified')
        with self.assertRaises(ValueError): self.update(model,2.5)

    def test_existing_eeprom_ceiling_never_exceeded(self):
        model=BottleSqueeze(48,46.5,320,0.)
        self.assertEqual(self.update(model,1.3).torque_limit,320)

    def test_errors_heat_stale_and_missing_contact_rejected(self):
        for kwargs in ({'temperature':55},{'status':32},{'torque_enabled':0},{'frame_age':2},
                       {'position':float('nan')},{'position':50}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                self.update(BottleSqueeze(48,46.5,500,0.),.1,**kwargs)
        for position,target in ((0,0),(48,48),(48,20)):
            with self.assertRaises(ValueError): BottleSqueeze(position,target,500,0.)

    def test_deformation_limit_is_not_grasp_success(self):
        item=self.update(BottleSqueeze(48,46.5,500,0.),.1,position=44.)
        self.assertTrue(item.done)
        self.assertEqual(item.target,44.)
        self.assertEqual(item.event,'closure_limit_inspect_object')

    def test_stronger_hold_survives_lift_latch_but_release_resets(self):
        holds=GripperHolds()
        self.assertEqual(holds.latch_compression('left',44.,48.,4.),44.)
        self.assertEqual(holds.latch('left',44.,48.),44.)
        self.assertEqual(holds.apply({'left':{'gripper':48.},'right':{'gripper':20.}})['left']['gripper'],44.)
        holds.latch('left',55.,49.)
        self.assertNotIn('left',holds.compression_preloads)
        self.assertEqual(holds.latch('left',40.,48.),46.5)
        with self.assertRaises(ValueError): holds.latch_compression('right',18.,20.,4.)


class FakeBus:
    def __init__(self,clock):
        self.clock=clock
        self.limit=300
        self.writes=[]
        self.heating=False
        self.bad_ack=False
    def read(self,name,joint,**kwargs):
        if name=='Torque_Limit':
            if self.bad_ack and self.limit==350:
                return 349
            return self.limit
        return {'Max_Torque_Limit':500,'Present_Temperature':56 if self.heating and self.clock[0]>.8 else 40,
                'Present_Current':0,'Present_Load':0,'Status':0,'Torque_Enable':1}[name]
    def write(self,name,joint,value,**kwargs):
        if name!='Torque_Limit': raise AssertionError('Unexpected register write')
        self.limit=value; self.writes.append(value)


class SqueezeDriverTests(unittest.TestCase):
    def run_driver(self,bus,clock,age=lambda:.1):
        targets=[]
        def sleep(dt): clock[0]+=dt
        result=execute_bottle_squeeze(bus,position_reader=lambda:48.,prior_target=46.5,
              live_frame_age=age,write_target=targets.append,emit=lambda record:None,
              now=lambda:clock[0],sleep=sleep)
        return result,targets
    def test_success_restores_ram_limit_but_returns_compressed_target(self):
        clock=[0.]; bus=FakeBus(clock)
        (decision,actual),targets=self.run_driver(bus,clock)
        self.assertEqual(bus.limit,300)
        self.assertIn(400,bus.writes)
        self.assertLess(decision.target,46.5)
        self.assertEqual(actual,48.)
        self.assertGreaterEqual(min(targets),44.)
    def test_heat_during_boost_restores_original_limit(self):
        clock=[0.]; bus=FakeBus(clock); bus.heating=True
        with self.assertRaises(ValueError): self.run_driver(bus,clock)
        self.assertIn(350,bus.writes)
        self.assertEqual(bus.limit,300)
    def test_readback_mismatch_restores_limit(self):
        clock=[0.]; bus=FakeBus(clock); bus.bad_ack=True
        with self.assertRaises(RuntimeError): self.run_driver(bus,clock)
        self.assertEqual(bus.limit,300)
    def test_camera_loss_restores_limit(self):
        clock=[0.]; bus=FakeBus(clock)
        with self.assertRaises(ValueError):
            self.run_driver(bus,clock,age=lambda:1. if clock[0]>.8 else .1)
        self.assertEqual(bus.limit,300)


if __name__ == '__main__': unittest.main()
