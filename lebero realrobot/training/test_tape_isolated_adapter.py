import torch
from torch import nn
from train_tape_isolated_adapter import IsolatedTimingPolicy
from tape_gripper_residual import ARM_INDICES


class MinimalParent(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(3,4), nn.SiLU(), nn.Linear(4,12))
    def forward(self, v, s, t, sp, dt):
        return self.adapter(v)[:,None].expand(-1,8,-1), {}


def test_isolation():
    torch.manual_seed(10)
    parent=MinimalParent()
    replacement=nn.Linear(4,12)
    model=IsolatedTimingPolicy(parent,replacement)
    before={k:v.clone() for k,v in parent.state_dict().items()}
    x=torch.randn(5,3)
    reference=parent(x,None,None,None,None)[0].detach()
    prediction=model(x,None,None,None,None)[0]
    assert torch.equal(prediction[...,ARM_INDICES],reference[...,ARM_INDICES])
    assert not torch.equal(prediction[...,[5,11]],reference[...,[5,11]])
    prediction.square().sum().backward()
    assert all(p.grad is None for p in parent.parameters())
    assert model.candidate_layer.weight.grad is not None
    assert all(torch.equal(before[k],v) for k,v in parent.state_dict().items())
    assert torch.equal(parent(x,None,None,None,None)[0],reference)


if __name__=='__main__':
    test_isolation()
    print('PASS: functional layer replacement, arm invariance, parent restoration and gradient isolation')
