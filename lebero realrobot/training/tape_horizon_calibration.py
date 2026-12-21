"""Offline gripper correction calibration; causal two-pass inference, no robot I/O."""
import torch
from torch import nn
from torch.func import functional_call
from tape_gripper_residual import ARM_INDICES


class HorizonCalibration(nn.Module):
    def __init__(self,horizon=8):
        super().__init__()
        self.weights=nn.Parameter(torch.ones(horizon,2))

    def forward(self,baseline,candidate):
        out=baseline.clone()
        out[...,[5,11]]=baseline[...,[5,11]]+self.weights*(candidate-baseline)[...,[5,11]]
        return out


class HorizonCalibratedTimingPolicy(nn.Module):
    """Share the original base; store only an alternative adapter layer and 16 gains."""
    def __init__(self,isolated_policy,calibration):
        super().__init__()
        self.isolated=isolated_policy
        self.calibration=calibration

    def forward(self,v,s,t,sp,dt):
        parent=self.isolated.parent
        baseline,out=parent(v,s,t,sp,dt)
        layer=self.isolated.candidate_layer
        proposal,_=functional_call(parent,{'adapter.2.weight':layer.weight,'adapter.2.bias':layer.bias},
                                   (v,s,t,sp,dt),strict=False)
        return self.calibration(baseline,proposal),out


def test_calibration():
    torch.manual_seed(14)
    base=torch.randn(3,8,12);cand=torch.randn(3,8,12)
    model=HorizonCalibration()
    pred=model(base,cand)
    assert torch.equal(pred[...,ARM_INDICES],base[...,ARM_INDICES])
    assert torch.allclose(pred[...,[5,11]],cand[...,[5,11]],atol=1e-6)
    with torch.no_grad():model.weights.zero_()
    assert torch.equal(model(base,cand),base)
    with torch.no_grad():model.weights.uniform_(0,2)
    assert torch.equal(model(base,base),base)
    pred=model(base,cand);pred.sum().backward()
    assert model.weights.grad.shape==(8,2)


if __name__=='__main__':
    test_calibration();print('PASS: arm isolation, zero-gain parity, nominal parity, differentiable 16 gains')
