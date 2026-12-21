import unittest
import torch
from tape_scene_constraints import domain_penalty


class ConstraintTests(unittest.TestCase):
    def test_peak_does_not_dilute_single_violating_joint_over_horizon(self):
        x=torch.zeros(2,8,12);x[:,4,2]=1.03;x.requires_grad_()
        mean=domain_penalty(x);peak=domain_penalty(x,reduction='peak')
        self.assertAlmostEqual(float(peak/mean),96.,places=4)
        peak.backward()
        self.assertEqual(int(torch.count_nonzero(x.grad)),2)
        self.assertTrue(bool((x.grad[:,4,2]>0).all()))

    def test_native_margin_is_scaled_per_joint_and_does_not_clip(self):
        x=torch.zeros(1,8,12);x[0,0,2]=.999;x[0,0,5]=-.998;x.requires_grad_()
        before=x.detach().clone()
        domain_penalty(x,margin_native=.2).backward()
        self.assertTrue(torch.equal(x.detach(),before))
        self.assertGreater(float(x.grad[0,0,2]),0.)
        self.assertLess(float(x.grad[0,0,5]),0.)
        self.assertEqual(float(x.grad[0,0,1]),0.)

    def test_feasible_motion_is_not_forced_to_zero(self):
        x=torch.tensor([-.9,.1,.8],requires_grad=True)
        loss=domain_penalty(x);loss.backward()
        self.assertEqual(float(loss),0.);self.assertTrue(torch.equal(x.grad,torch.zeros_like(x)))

    def test_only_outside_domain_receives_gradient(self):
        x=torch.tensor([-1.2,.5,1.3],requires_grad=True)
        domain_penalty(x).backward()
        self.assertLess(float(x.grad[0]),0.)
        self.assertEqual(float(x.grad[1]),0.)
        self.assertGreater(float(x.grad[2]),0.)

    def test_nonfinite_rejected(self):
        for value in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):domain_penalty(torch.tensor([value]))

    def test_larger_training_margin_tightens_without_changing_prediction(self):
        x=torch.full((1,8,12),.99,requires_grad=True)
        before=x.detach().clone()
        self.assertGreater(float(domain_penalty(x,margin_native=2)),float(domain_penalty(x,margin_native=1)))
        self.assertTrue(torch.equal(x.detach(),before))
        with self.assertRaises(ValueError):domain_penalty(x,margin_native=6)


if __name__=='__main__':unittest.main()
