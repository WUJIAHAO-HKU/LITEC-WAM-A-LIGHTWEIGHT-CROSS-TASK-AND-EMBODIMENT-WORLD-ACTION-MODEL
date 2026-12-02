import unittest
import torch
from torch import nn
from spatial_future_feedback import SpatialFutureFeedback,LocalVelocityFutureFeedback,ActionResidualFutureFeedback,DistinctFutureFeedback,ContextualFutureFeedback,SceneContextFutureFeedback


class Dynamics(nn.Module):
    def forward(self,x):return x,None,None,None


class Codec(nn.Module):
    def encode(self,x):return torch.nn.functional.pad(x,(0,4))


class Base(nn.Module):
    def __init__(self):
        super().__init__();self.hidden=8;self.horizon=4
        self.action_codec=Codec();self.action_projection=nn.Linear(16,8)
        self.backbone=nn.Module();self.backbone.dynamics=Dynamics()
        self.backbone.step_embedding=nn.Parameter(torch.zeros(4,8))
        self.head=nn.Linear(8,48)
    def flow_prediction(self,out):return self.head(out['condition']).reshape(-1,4,12)


class Parent(nn.Module):
    def __init__(self):super().__init__();self.base=Base()
    def forward(self,v,s,t,sp,dt):
        context=v.mean((1,2));out=dict(context=context,condition=context)
        return self.base.flow_prediction(out),out


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);self.model=SpatialFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)
        self.args=(torch.randn(3,5,2,8),torch.randn(3,5,12),torch.ones(3,dtype=torch.long),torch.randn(3,5,2,8,4,4),torch.zeros(3,5,7))
    def randomize(self):
        for p in [*self.model.spatial_dynamics.parameters(),*self.model.spatial_feedback.parameters()]:nn.init.normal_(p,std=.03)
    def test_initial_exact_parity(self):
        pred,out=self.model(*self.args);torch.testing.assert_close(pred,out['baseline'],rtol=0,atol=0)
    def test_zero_and_off_exact_parity_after_training(self):
        self.randomize()
        for mode in ('zero','off'):
            pred,out=self.model(*self.args,feedback=mode);torch.testing.assert_close(pred,out['baseline'],rtol=0,atol=0)
    def test_action_gradients_reach_dynamics_not_parent(self):
        self.randomize();pred,_=self.model(*self.args);pred.square().sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.model.spatial_dynamics.parameters()),0)
        self.assertTrue(all(p.grad is None for p in self.model.parent.parameters()))
    def test_future_actions_cannot_affect_earlier_predictions(self):
        self.randomize();q=torch.randn(3,4,12);other=q.clone();other[:,2:]+=7
        context=torch.randn(3,8);current=self.model.tokens(self.args[3][:,-1])
        a=self.model.forecast(context,q,current);b=self.model.forecast(context,other,current)
        torch.testing.assert_close(a[:,:2],b[:,:2],rtol=0,atol=0)
        self.assertGreater(float((a[:,2:]-b[:,2:]).abs().sum()),0)
    def test_other_task_unchanged(self):
        self.randomize();args=list(self.args);args[2]=torch.zeros(3,dtype=torch.long)
        pred,out=self.model(*args);torch.testing.assert_close(pred,out['baseline'],rtol=0,atol=0)
    def test_spatial_positions_not_averaged(self):
        a=self.args[3].clone();b=a.flip(-1)
        self.assertGreater(float((self.model.tokens(a)-self.model.tokens(b)).abs().sum()),0)
    def test_checkpoint_contains_no_parent(self):
        self.assertTrue(all(not k.startswith('parent.') for k in self.model.adapter_state()))
    def test_frozen_world_feedback_stage(self):
        self.randomize()
        self.model.freeze_world_train_feedback()
        pred,out=self.model(*self.args)
        torch.testing.assert_close(pred,out['baseline'],rtol=0,atol=0)
        saved={k:v.clone() for k,v in self.model.state_dict().items() if not k.startswith('spatial_feedback.')}
        opt=torch.optim.Adam(self.model.spatial_feedback.parameters(),lr=.001)
        pred.square().mean().backward();opt.step()
        self.assertTrue(all(p.grad is None for k,p in self.model.named_parameters() if not k.startswith('spatial_feedback.')))
        for k,v in saved.items():torch.testing.assert_close(self.model.state_dict()[k],v,rtol=0,atol=0)
        zero,out=self.model(*self.args,feedback='zero')
        torch.testing.assert_close(zero,out['baseline'],rtol=0,atol=0)


class LocalFeedbackTests(FeedbackTests):
    def setUp(self):
        super().setUp()
        self.model=LocalVelocityFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)
        self.args=(*self.args[:-1],torch.ones(3,5,7)*.2)
    def test_legacy_parity_after_training(self):
        self.randomize();args=(*self.args[:-1],torch.zeros(3,5,7))
        pred,out=self.model(*args);torch.testing.assert_close(pred,out['baseline'],rtol=0,atol=0)


class ActionResidualTests(LocalFeedbackTests):
    def setUp(self):
        super().setUp()
        self.model=ActionResidualFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)

    def test_cached_descriptor_matches_forward(self):
        self.randomize();pred,out=self.model(*self.args)
        descriptor=self.model.descriptor(out['spatial_future']-out['current_tokens'][:,None])
        timing=self.args[-1];gate=timing[...,[0,1,3,4,6]].amax((1,2)).clamp(0,1)
        other=self.model.actions_from_descriptor(out['baseline'],descriptor,gate)
        torch.testing.assert_close(pred,other,rtol=0,atol=0)


class DistinctFeedbackTests(ActionResidualTests):
    def setUp(self):
        super().setUp()
        self.model=DistinctFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)
        self.model.fit_descriptor_statistics(torch.randn(30,3*2*16*4)+2)

    def test_common_direction_removed(self):
        descriptor=self.model.common_direction[None]*3
        self.assertLess(float(self.model.transform_descriptor(descriptor).abs().max()),1e-5)

    def test_zero_descriptor_remains_zero(self):
        zero=torch.zeros(3,3*2*16*4)
        torch.testing.assert_close(self.model.transform_descriptor(zero),zero,rtol=0,atol=0)


class ContextualFeedbackTests(DistinctFeedbackTests):
    def setUp(self):
        super().setUp()
        self.model=ContextualFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)
        self.model.fit_descriptor_statistics(torch.randn(30,3*2*16*4)+2)

    def test_action_context_changes_correction(self):
        self.randomize();d=torch.randn(3,3*2*16*4);gate=torch.ones(3)
        a=torch.zeros(3,4,12);b=torch.ones_like(a)*.5
        da=self.model.actions_from_descriptor(a,d,gate)-a
        db=self.model.actions_from_descriptor(b,d,gate)-b
        self.assertGreater(float((da-db).abs().sum()),1e-7)


class SceneFeedbackTests(DistinctFeedbackTests):
    def setUp(self):
        super().setUp()
        self.model=SceneContextFutureFeedback(Parent(),channels=4,rank=16,feedback_rank=8)
        self.model.fit_descriptor_statistics(torch.randn(30,384)+2)
        self.model.fit_observation_statistics(torch.randn(30,140))

    def test_cached_descriptor_matches_forward(self):
        self.randomize();pred,out=self.model(*self.args)
        descriptor=self.model.descriptor(out['spatial_future']-out['current_tokens'][:,None])
        observation=self.model.scene_observation(out['current_tokens'],self.args[1])
        timing=self.args[-1];gate=timing[...,[0,1,3,4,6]].amax((1,2)).clamp(0,1)
        other=self.model.actions_from_descriptor(out['baseline'],descriptor,gate,observation)
        torch.testing.assert_close(pred,other,rtol=0,atol=0)

    def test_observation_required(self):
        with self.assertRaises(ValueError):
            self.model.actions_from_descriptor(torch.zeros(3,4,12),torch.zeros(3,384),torch.ones(3))

    def test_scene_changes_correction(self):
        self.randomize();baseline=torch.zeros(3,4,12);d=torch.randn(3,384);gate=torch.ones(3)
        a=self.model.actions_from_descriptor(baseline,d,gate,torch.zeros(3,140))
        b=self.model.actions_from_descriptor(baseline,d,gate,torch.ones(3,140))
        self.assertGreater(float((a-b).abs().sum()),1e-7)


if __name__=='__main__':unittest.main()
