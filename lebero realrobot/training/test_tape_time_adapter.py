import unittest
import torch
from torch import nn
from tape_time_adapter import TimeAwareTapePolicy


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__();self.hidden=4;self.horizon=8
        self.spatial_observation_adapter=nn.ModuleList([nn.Linear(64,4) for _ in range(2)])
        self.fuse=nn.Linear(20,4);self.anchor=nn.Linear(4,96)
        self.world_feedback=nn.Linear(4,4);self.feedback_norm=nn.LayerNorm(4)
    def task_context(self,v,s,t):return self.fuse(torch.cat((v.flatten(2),s),-1)).mean(1)
    def world(self,v,s,t,a,context):
        return {'future':v[:,-1,None].expand(-1,8,-1,-1)+context[:,None,None]*.01}
    def flow_prediction(self,out):return out['anchor']


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0);self.m=TimeAwareTapePolicy(FakeBase(),width=8)
        self.v=torch.randn(2,5,2,4);self.s=torch.randn(2,5,12)
        self.sp=torch.randn(2,5,2,4,4,4);self.t=torch.ones(2,dtype=torch.long)
    def test_zero_metadata_stays_identical_after_parameter_change(self):
        zero=torch.zeros(2,5,7)
        a,_=self.m(self.v,self.s,self.t,self.sp,zero)
        with torch.no_grad():
            for p in self.m.adapter.parameters():p.add_(torch.randn_like(p))
        b,_=self.m(self.v,self.s,self.t,self.sp,zero)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    def test_only_adapter_receives_gradients(self):
        a,_=self.m(self.v,self.s,self.t,self.sp,torch.ones(2,5,7))
        a.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in self.m.base.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.m.adapter.parameters()))
    def test_invalid_timing_rejected(self):
        for dt in (torch.zeros(2,5,6),torch.full((2,5,7),float('nan')),torch.full((2,5,7),-1.)):
            with self.assertRaises(ValueError):self.m(self.v,self.s,self.t,self.sp,dt)


if __name__=='__main__':unittest.main()
