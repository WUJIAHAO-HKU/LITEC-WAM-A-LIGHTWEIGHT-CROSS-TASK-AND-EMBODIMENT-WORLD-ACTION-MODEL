import unittest
import torch
from training.tape_critical_stages import critical_loss, stage_masks, stage_metrics


class CriticalStageTests(unittest.TestCase):
    def test_transition_not_contact_gap(self):
        t=torch.zeros(2,8,12);t[1,4:,5]=-.1
        m=stage_masks([(0,10),(0,11)],[{'recording':'demo'}],
            {'episodes':{'demo':{'approach_grasp':[10,20]}}},t)
        self.assertEqual(m['gripper_closing_transition'].tolist(),[False,True])
        self.assertFalse(m['gripper_opening_transition'].any())

    def test_exact_real_reversal_zero(self):
        t=torch.randn(4,8,12);p=t.clone().requires_grad_()
        loss=critical_loss(p,t,{'placement':torch.ones(4,dtype=torch.bool)})
        self.assertEqual(float(loss),0.)
        loss.backward();self.assertEqual(float(p.grad.abs().max()),0.)

    def test_gripper_event_only_gripper_gradient(self):
        p=torch.ones(2,8,12,requires_grad=True);t=torch.zeros_like(p)
        critical_loss(p,t,{'gripper_closing_transition':torch.ones(2,dtype=torch.bool)}).backward()
        self.assertEqual(float(p.grad[:,:,:5].abs().max()),0.)
        self.assertGreater(float(p.grad[:,:,5].abs().sum()),0.)

    def test_native_metrics_and_empty(self):
        p=torch.zeros(2,8,12);p[:,:,5]=.02
        r=stage_metrics(p,torch.zeros_like(p),{'all':torch.ones(2,dtype=torch.bool),'empty':torch.zeros(2,dtype=torch.bool)})
        self.assertEqual(r['all']['maximum'],1.)
        self.assertNotIn('empty',r)

    def test_peak_penalty_focuses_largest_coordinates(self):
        p=torch.full((1,8,12),.001);p[0,7,3]=.1;p.requires_grad_()
        t=torch.zeros_like(p);mask={'transport':torch.ones(1,dtype=torch.bool)}
        base=critical_loss(p,t,mask);boost=critical_loss(p,t,mask,peak_weight=.25)
        self.assertGreater(float(boost),float(base))
        boost.backward();self.assertGreater(float(p.grad[0,7,3]),float(p.grad[0,7,2]))


if __name__=='__main__':unittest.main()
