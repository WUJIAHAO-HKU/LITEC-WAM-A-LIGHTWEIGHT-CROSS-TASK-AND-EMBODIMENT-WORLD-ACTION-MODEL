import unittest
import torch
from training.bounded_action import bounded_action,inverse_bounded_action


class BoundTests(unittest.TestCase):
    def test_finite_range_and_monotonicity(self):
        x=torch.linspace(-100,100,100001)
        y=bounded_action(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertLessEqual(float(y.abs().max()),1.)
        self.assertTrue((y.diff()>=0).all())

    def test_identity_interior(self):
        x=torch.linspace(-.98,.98,1000)
        torch.testing.assert_close(x,bounded_action(x),rtol=0,atol=0)

    def test_inverse_real_targets_and_endpoints(self):
        y=torch.linspace(-1,1,10001)
        torch.testing.assert_close(bounded_action(inverse_bounded_action(y)),y,rtol=0,atol=2e-7)

    def test_gradient_exists_near_limit(self):
        x=torch.tensor([-.999,-.98,.98,.999],requires_grad=True)
        bounded_action(x).sum().backward()
        self.assertTrue((x.grad>0).all())

    def test_invalid_labels_rejected(self):
        for x in (float('nan'),1.01,-1.01):
            with self.assertRaises(ValueError):inverse_bounded_action(torch.tensor([x]))


if __name__=='__main__':unittest.main()
