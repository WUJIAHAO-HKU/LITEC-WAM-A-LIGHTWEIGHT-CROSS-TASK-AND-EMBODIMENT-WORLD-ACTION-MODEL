import unittest
import torch
from center_timing_hold_bias import centered_bias


class CenteringTests(unittest.TestCase):
    def test_mean_gated_context_update_is_zero(self):
        torch.manual_seed(3)
        hidden=torch.randn(30,5,7,dtype=torch.float64);gate=torch.rand(30,5,1,dtype=torch.float64)
        parent_weight=torch.randn(11,7,dtype=torch.float64);parent_bias=torch.randn(11,dtype=torch.float64)
        candidate_weight=parent_weight+torch.randn_like(parent_weight)*.01
        bias=centered_bias(parent_weight,parent_bias,candidate_weight,(hidden*gate).sum((0,1)),gate.sum())
        delta=((hidden@(candidate_weight-parent_weight).T+bias-parent_bias)*gate).sum((0,1))
        torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=1e-12)

    def test_equal_weights_keep_parent_bias(self):
        w=torch.randn(11,7);b=torch.randn(11)
        torch.testing.assert_close(centered_bias(w,b,w,torch.ones(7),torch.tensor(3.)),b,rtol=0,atol=0)

    def test_zero_gate_rejected(self):
        with self.assertRaises(ValueError):centered_bias(torch.zeros(2,3),torch.zeros(2),torch.ones(2,3),torch.ones(3),torch.tensor(0.))


if __name__=='__main__':unittest.main()
