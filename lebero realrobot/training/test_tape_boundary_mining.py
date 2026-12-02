import unittest
import torch
import numpy as np
from tape_boundary_mining import boundary_excess, real_label_boundary_loss, select_hard_indices, retained_hard_batch


class MiningTests(unittest.TestCase):
    def test_selects_worst_raw_windows_in_native_units(self):
        x=torch.zeros(4,8,12)
        x[0,3,2]=1.001;x[1,0,5]=1.01;x[2,1,8]=1.02
        self.assertEqual(select_hard_indices(x,limit=2,margin_native=0),[2,1])

    def test_inward_margin_catches_near_boundary_without_clipping(self):
        x=torch.zeros(1,8,12);x[0,0,2]=.9998
        original=x.clone()
        self.assertEqual(select_hard_indices(x,margin_native=0),[])
        self.assertEqual(select_hard_indices(x,margin_native=.05),[0])
        torch.testing.assert_close(x,original)

    def test_real_target_drives_both_sides_inward(self):
        x=torch.zeros(1,8,12);x[0,0,2]=1.004;x[0,1,7]=-1.002;x.requires_grad_()
        target=x.detach().clone();target[0,0,2]=.996;target[0,1,7]=-.99
        real_label_boundary_loss(x,target).backward()
        self.assertGreater(float(x.grad[0,0,2]),0)
        self.assertLess(float(x.grad[0,1,7]),0)
        self.assertEqual(int(torch.count_nonzero(x.grad)),2)

    def test_interior_has_zero_loss_and_gradient(self):
        x=torch.full((2,8,12),.3,requires_grad=True)
        loss=real_label_boundary_loss(x,torch.zeros_like(x));loss.backward()
        self.assertEqual(float(loss),0.)
        self.assertEqual(int(torch.count_nonzero(x.grad)),0)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):boundary_excess(torch.zeros(2,12))
        with self.assertRaises(ValueError):boundary_excess(torch.full((1,8,12),float('nan')))
        with self.assertRaises(ValueError):select_hard_indices(torch.zeros(1,8,12),0)

    def test_repaired_windows_are_retained_after_zero_violations(self):
        old=[(0,4),(1,6),(2,7)]
        pool,batch=retained_hard_batch(old,[],64,np.random.default_rng(7))
        self.assertEqual(pool,old);self.assertEqual(set(batch),set(old))

    def test_new_worst_and_past_windows_share_batch_without_duplicates(self):
        pool,batch=retained_hard_batch([(0,4),(1,6)],[(2,8),(0,4)],2,np.random.default_rng(7))
        self.assertEqual(len(pool),3);self.assertEqual(batch[0],(2,8))
        self.assertEqual(len(set(batch)),2)


if __name__=='__main__':unittest.main()
