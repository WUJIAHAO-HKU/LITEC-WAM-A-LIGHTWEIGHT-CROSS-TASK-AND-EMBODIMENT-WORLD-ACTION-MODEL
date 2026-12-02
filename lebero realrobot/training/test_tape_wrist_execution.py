import unittest
import numpy as np
import torch
from tape_wrist_execution import WristResidual,actuator_features

class WristTests(unittest.TestCase):
    def test_only_wrist_changes_and_nominal_is_unchanged(self):
        m=WristResidual(10);base=torch.randn(4,8,12);feat=torch.randn(4,10)
        with torch.no_grad():m.head[-1].bias.fill_(3)
        pred=m(base,feat,torch.ones(4));idx=[i for i in range(12) if i!=9]
        self.assertTrue(torch.equal(pred[...,idx],base[...,idx]))
        self.assertLessEqual(float((pred[...,9]-base[...,9]).abs().max()),.020001)
        self.assertTrue(torch.equal(m(base,feat,torch.zeros(4)),base))
    def test_causal_actuator_features(self):
        q=np.arange(96.).reshape(8,12);u=q+3;t=np.arange(8)*.1
        a=actuator_features(q,u,t,3)
        q[4:]=9999;u[4:]=-9999;t[4:]+=90
        np.testing.assert_array_equal(a,actuator_features(q,u,t,3))
    def test_zero_initial_residual(self):
        m=WristResidual(10);b=torch.randn(2,8,12)
        self.assertTrue(torch.equal(b,m(b,torch.randn(2,10),torch.ones(2))))

if __name__=='__main__':unittest.main()
