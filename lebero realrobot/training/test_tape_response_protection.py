import unittest
import torch
from tape_response_protection import orthonormal_span,remove_protected_component,ResponseProtector


class ResponseTests(unittest.TestCase):
    def test_finite_clean_inputs_keep_linear_and_nonlinear_responses(self):
        torch.manual_seed(3)
        x=torch.randn(5,20);q,error=orthonormal_span(x)
        w=torch.randn(4,20);delta=remove_protected_component(torch.randn_like(w),q)
        torch.testing.assert_close(x@(w+delta).T,x@w.T,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(torch.nn.functional.silu(x@(w+delta).T),torch.nn.functional.silu(x@w.T),atol=3e-6,rtol=3e-6)
        self.assertGreater(float(delta.norm()),0)
    def test_new_input_can_still_change(self):
        q,_=orthonormal_span(torch.tensor([[1.,0.,0.],[0.,1.,0.]]))
        delta=remove_protected_component(torch.ones(1,3),q)
        torch.testing.assert_close(delta,torch.tensor([[0.,0.,1.]]))
    def test_response_restore_after_adam_style_update(self):
        torch.manual_seed(5)
        adapters=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(32,4),torch.nn.SiLU(),torch.nn.Linear(4,2)) for _ in range(2)])
        maps=[torch.randn(5,2,2,4,4)]
        protection=ResponseProtector(adapters,maps)
        expected=[a(maps[0][:,i].flatten(1)).detach() for i,a in enumerate(adapters)]
        with torch.no_grad():
            for w in protection.weights:w.add_(torch.randn_like(w)*.1)
        protection.restore()
        for i,a in enumerate(adapters):
            torch.testing.assert_close(a(maps[0][:,i].flatten(1)),expected[i],atol=1e-6,rtol=1e-6)
    def test_invalid_inputs_fail(self):
        for x in [torch.eye(3),torch.full((2,3),float('nan'))]:
            with self.assertRaises(ValueError):orthonormal_span(x)


if __name__=='__main__':unittest.main()
