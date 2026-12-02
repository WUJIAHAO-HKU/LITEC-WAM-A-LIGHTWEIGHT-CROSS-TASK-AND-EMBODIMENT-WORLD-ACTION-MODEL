import unittest
from types import SimpleNamespace
import torch
from command_future_refeedback import action_from_forecast,refine_proposal

class Base:
    def __init__(self):self.seen=[]
    def world_feedback(self,x):return x
    def feedback_norm(self,x):return x
    def flow_prediction(self,out):return out['condition'][:,None,:].expand(-1,8,-1)
    def world(self,v,s,t,a,c):
        self.seen.append(a.clone());return {'future':a[:,:,None,:].expand(-1,-1,2,-1)*.2}

class FakePolicy:
    def __init__(self):self.base=Base()
    def __call__(self,v,s,t,sp,dt):
        out={'context':torch.ones(2,12),'future':torch.zeros(2,8,2,12),'condition':torch.ones(2,12),'current':torch.zeros(2,1,12)}
        return self.base.flow_prediction(out),out

class FeedbackTests(unittest.TestCase):
    def inputs(self):return torch.zeros(2,5,2,12),None,None,None,None
    def test_zero_gain_identity_and_no_labels(self):
        p=FakePolicy();x=self.inputs();a,_=p(*x);b,_=refine_proposal(p,*x,gain=0)
        self.assertTrue(torch.equal(a,b))
    def test_paired_future_uses_returned_action(self):
        p=FakePolicy();b,out=refine_proposal(p,*self.inputs(),paired_forecast=True)
        self.assertTrue(torch.equal(p.base.seen[0],out['initial_action']))
        self.assertTrue(torch.equal(p.base.seen[-1],b))
        self.assertFalse(out['execution_authorized'])
    def test_no_mutation(self):
        p=FakePolicy();v,*_=self.inputs();_,out=p(*self.inputs());old=out['condition'].clone()
        action_from_forecast(p,v,out,{'future':torch.ones(2,8,2,12)},.25)
        self.assertTrue(torch.equal(old,out['condition']))

if __name__=='__main__':unittest.main()
