import unittest
import torch
from training.tape_prefix_focus import prefix_focus_loss,prefix_focus_metrics,multistep_tail_loss,multistep_tail_metrics


class PrefixFocusTests(unittest.TestCase):
    def batch(self):
        target=torch.arange(8,dtype=torch.float32)[None,:,None].repeat(3,1,12)*.01
        offsets=torch.tensor([1,2,3])
        following=torch.stack([target[i]+d*.01 for i,d in enumerate(offsets)])
        return target,following,offsets

    def test_exact_truth_has_zero_loss_even_when_moving(self):
        y,yn,d=self.batch();r=prefix_focus_loss(y,yn,y,yn,d)
        self.assertAlmostEqual(float(r['supervised']),0.)
        self.assertAlmostEqual(float(r['distill']),0.)

    def test_teacher_is_detached_but_old_future_receives_gradient(self):
        y,yn,d=self.batch();p=(y+.01).requires_grad_();n=yn.clone().requires_grad_()
        r=prefix_focus_loss(p,n,y,yn,d);r['distill'].backward()
        self.assertIsNone(n.grad);self.assertGreater(float(p.grad.abs().sum()),0.)

    def test_wrong_teacher_not_used(self):
        y,yn,d=self.batch();p=y+.01;n=yn+.02
        r=prefix_focus_loss(p,n,y,yn,d)
        self.assertEqual(float(r['distill']),0.)
        self.assertGreater(float(r['supervised']),0.)

    def test_correct_static_labels_never_force_motion(self):
        y=torch.zeros(3,8,12);d=torch.tensor([1,2,3])
        r=prefix_focus_loss(y,y,y,y,d)
        self.assertEqual(float(r['supervised']+r['distill']),0.)

    def test_first_slot_not_changed_by_extra_supervised_term(self):
        y,yn,d=self.batch();p=(y+.01).requires_grad_()
        prefix_focus_loss(p,yn,y,yn,d)['supervised'].backward()
        self.assertEqual(float(p.grad[:,0].abs().sum()),0.)
        self.assertGreater(float(p.grad[:,1:4].abs().sum()),0.)

    def test_misaligned_labels_fail(self):
        y,yn,d=self.batch();yn[0,0,1]+=.01
        with self.assertRaises(ValueError):prefix_focus_loss(y,yn,y,yn,d)

    def test_invalid_offsets_fail(self):
        y,yn,d=self.batch()
        for bad in (torch.tensor([0,2,3]),torch.tensor([1,2,4]),d.float()):
            with self.assertRaises(ValueError):prefix_focus_loss(y,yn,y,yn,bad)

    def test_metric_truth_has_zero_conflicts(self):
        y,yn,d=self.batch();p=torch.cat([y,yn]);q=torch.zeros(6,5,12)
        m=prefix_focus_metrics(p,p,q,torch.arange(3),torch.arange(3)+3,d,torch.ones(12)*4)
        self.assertEqual(m['rejected'],0);self.assertAlmostEqual(m['disagreement_mae'],0.,places=5)

    def test_long_offsets_require_explicit_mode(self):
        y,_,_=self.batch();d=torch.tensor([4,6,7])
        yn=torch.stack([y[i]+j*.01 for i,j in enumerate(d)])
        with self.assertRaises(ValueError):prefix_focus_loss(y,yn,y,yn,d)
        r=prefix_focus_loss(y,yn,y,yn,d,max_offset=7)
        self.assertEqual(float(r['supervised']+r['distill']),0.)

    def test_tail_loss_zero_for_true_stop_and_reversal(self):
        y=torch.randn(4,8,12)*.01
        self.assertEqual(float(multistep_tail_loss(y,y)),0.)

    def test_tail_loss_has_no_direct_first_step_gradient(self):
        y=torch.zeros(4,8,12);p=torch.full_like(y,.01,requires_grad=True)
        multistep_tail_loss(p,y).backward()
        self.assertEqual(float(p.grad[:,0].abs().sum()),0.)
        self.assertGreater(float(p.grad[:,7].abs().sum()),float(p.grad[:,1].abs().sum()))

    def test_outlier_windows_receive_more_weight(self):
        y=torch.zeros(8,8,12);p=y.clone();p[:,:,0]=.001
        p[-1,:,0]=.01;p.requires_grad_();multistep_tail_loss(p,y).backward()
        self.assertGreater(float(p.grad[-1,1:,0].abs().sum()),float(p.grad[0,1:,0].abs().sum()))

    def test_tail_metrics_use_native_units(self):
        y=torch.zeros(2,8,12);p=y.clone();p[:,1:,0]=.01
        m=multistep_tail_metrics(p,y)
        self.assertAlmostEqual(m['tail_max'],1.)
        self.assertAlmostEqual(m['tail_mae'],1/12,places=6)
        self.assertEqual(m['per_step_mae'][0],0.)

    def test_tail_rejects_bad_shape_and_nonfinite(self):
        y=torch.zeros(2,8,12)
        with self.assertRaises(ValueError):multistep_tail_loss(y[:,:4],y)
        y[0,0,0]=float('nan')
        with self.assertRaises(ValueError):multistep_tail_loss(y,y)


if __name__=='__main__':unittest.main()
