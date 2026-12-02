import unittest
from types import SimpleNamespace
import torch
from command_conditioned_forecast import forecast_command_prefix

class FakeWorld:
    horizon=8
    def world(self,v,s,t,a,c):
        self.actions=a.clone();return {'next_state':a.clone(),'future':a.cumsum(1)}

class ForecastTests(unittest.TestCase):
    def test_only_supplied_prefix_is_verified(self):
        base=FakeWorld();p=SimpleNamespace(base=base)
        cmd=torch.zeros(1,1,12);cmd[...,5]=30;cmd[...,11]=40;cmd[...,9]=7
        old=cmd.clone();r=forecast_command_prefix(p,torch.zeros(1,5,2,4),None,None,None,cmd)
        self.assertEqual(r['valid_command_prefix'].tolist(),[True]+[False]*7)
        self.assertTrue(torch.allclose(r['conditioned_native_actions'][:,0],cmd[:,0]))
        self.assertTrue(torch.equal(cmd,old));self.assertFalse(r['robot_commands_sent'])
    def test_invalid_domain_rejected_not_clamped(self):
        cmd=torch.zeros(1,1,12);cmd[...,5]=-1
        with self.assertRaises(ValueError):forecast_command_prefix(SimpleNamespace(base=FakeWorld()),torch.zeros(1,5,2,4),None,None,None,cmd)

if __name__=='__main__':unittest.main()
