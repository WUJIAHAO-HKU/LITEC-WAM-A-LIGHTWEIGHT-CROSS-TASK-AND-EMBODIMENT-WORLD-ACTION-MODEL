import unittest
import torch
from global_view_shift import shift_global


class Tests(unittest.TestCase):
    def test_right_left_and_no_wrap(self):
        rgb=torch.arange(64).reshape(1,1,1,1,1,64).expand(2,5,2,3,64,64).clone()
        right=shift_global(rgb,3)
        left=shift_global(rgb,-3)
        self.assertTrue(torch.equal(right[:,:,0,...,3:],rgb[:,:,0,...,:-3]))
        self.assertTrue(torch.equal(left[:,:,0,...,:-3],rgb[:,:,0,...,3:]))
        self.assertEqual(float(right[:,:,0,...,:3].max()),0.)
        self.assertEqual(float(left[:,:,0,...,-3:].min()),63.)
        self.assertTrue(torch.equal(right[:,:,1],rgb[:,:,1]))
        self.assertTrue(torch.equal(left[:,:,1],rgb[:,:,1]))
        self.assertEqual(int(rgb[0,0,0,0,0,0]),0)

    def test_history_consistent_and_identity(self):
        rgb=torch.randint(0,256,(2,1,2,3,64,64)).expand(-1,5,-1,-1,-1,-1).clone()
        result=shift_global(rgb,4)
        self.assertTrue(torch.equal(result[:,0],result[:,4]))
        self.assertTrue(torch.equal(shift_global(rgb,0),rgb))

    def test_invalid_shifts_rejected(self):
        with self.assertRaises(ValueError):
            shift_global(torch.zeros(1,5,2,3,64,64),9)


if __name__=='__main__':
    unittest.main()
