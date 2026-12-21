import unittest
import torch
from tape_domain_gradients import balanced_gradients


class DomainGradientTests(unittest.TestCase):
    def test_large_augmentation_is_capped_by_group(self):
        c=[torch.tensor([1.,0.]),torch.tensor([0.,2.])]
        a=[torch.tensor([0.,100.]),torch.tensor([200.,0.])]
        result,stats=balanced_gradients(c,a,['spatial','other'])
        torch.testing.assert_close(result[0],torch.tensor([1.,.5]))
        torch.testing.assert_close(result[1],torch.tensor([1.,2.]))
        self.assertAlmostEqual(stats['spatial']['augmentation_scale'],.01)

    def test_unused_and_zero_gradients_are_finite(self):
        result,_=balanced_gradients([None,torch.zeros(2)],[None,torch.ones(2)],['a','b'])
        self.assertIsNone(result[0]);torch.testing.assert_close(result[1],torch.zeros(2))

    def test_clean_gradient_without_augmentation_preserved(self):
        result,_=balanced_gradients([torch.ones(2)],[None],['same'])
        torch.testing.assert_close(result[0],torch.ones(2))

    def test_nonfinite_and_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):balanced_gradients([torch.ones(1)],[],['a'])
        with self.assertRaises(ValueError):balanced_gradients([torch.ones(1)],[torch.tensor([float('nan')])],['a'])


if __name__=='__main__':unittest.main()
