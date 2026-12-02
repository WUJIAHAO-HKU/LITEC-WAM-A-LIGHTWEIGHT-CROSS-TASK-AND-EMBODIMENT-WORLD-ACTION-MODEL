import torch
from tape_gripper_residual import GripperResidual, ARM_INDICES, timing_gate


def test_invariants():
    torch.manual_seed(3)
    model = GripperResidual(20, 8)
    base = torch.randn(9, 8, 12)
    features = torch.randn(9, 20)
    assert torch.equal(model(base, features, torch.ones(9)), base)
    with torch.no_grad():
        model.head[-1].weight.normal_()
    result = model(base, features, torch.ones(9))
    assert torch.equal(result[..., ARM_INDICES], base[..., ARM_INDICES])
    assert torch.equal(model(base, features, torch.zeros(9)), base)
    assert float(((result - base)[..., [5, 11]] * 50).abs().max()) <= 2.00002
    assert torch.equal(timing_gate(torch.zeros(9, 5, 7)), torch.zeros(9))
    model.zero_grad()
    result[..., ARM_INDICES].sum().backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters())


if __name__ == '__main__':
    test_invariants()
    print('PASS: zero-init, nominal parity, arm invariance, residual bound, arm gradient isolation')
