import unittest
import torch
from training.tape_execution_memory import ExecutionMemory, history_features, shifted_goals


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1); self.m=ExecutionMemory(8,16).eval()
        self.x=torch.randn(2,9,41)

    def test_zero_initialization(self):
        out,_=self.m(self.x)
        self.assertEqual(float(out.abs().max()),0.)

    def test_stream_equals_full_history(self):
        torch.nn.init.normal_(self.m.output.weight,std=.02)
        full,_=self.m(self.x);hidden=None;parts=[]
        for i in range(9):
            out,hidden=self.m(self.x[:,i:i+1],hidden);parts.append(out)
        torch.testing.assert_close(full,torch.cat(parts,1),atol=1e-6,rtol=1e-5)

    def test_no_future_leak(self):
        torch.nn.init.normal_(self.m.output.weight,std=.02)
        out,_=self.m(self.x);changed=self.x.clone();changed[:,5:]+=100
        new,_=self.m(changed);torch.testing.assert_close(out[:,:5],new[:,:5])

    def test_history_affects_identical_latest_input(self):
        torch.nn.init.normal_(self.m.output.weight,std=.02)
        other=self.x.clone();other[:,:-1]+=2
        a,_=self.m(self.x);b,_=self.m(other)
        self.assertGreater(float((a[:,-1]-b[:,-1]).abs().max()),1e-6)

    def test_reset_is_explicit_and_repeatable(self):
        a,h=self.m(self.x); b,h2=self.m(self.x,None)
        torch.testing.assert_close(h,h2);torch.testing.assert_close(a,b)

    def test_labels_shift_strictly_backwards(self):
        q=torch.zeros(7,12);a=torch.arange(84.).reshape(7,12)
        p=shifted_goals(q,a)
        torch.testing.assert_close(p[0],q[0]);torch.testing.assert_close(p[1:],a[:-1])
        a[-1]+=100;torch.testing.assert_close(p,shifted_goals(q,a))

    def test_history_features_and_gap(self):
        v=torch.zeros(1,3,2,8);q=torch.zeros(1,3,12);g=q+.2;dt=torch.ones(1,3,1)*.094
        f=history_features(v,q,g,dt)
        torch.testing.assert_close(f[...,28:40],g-q)
        dt[:,1]=2
        with self.assertRaises(ValueError):history_features(v,q,g,dt)


if __name__=='__main__':unittest.main()
