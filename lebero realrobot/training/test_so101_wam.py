import unittest
import torch
from so101_wam import SO101WAM, SparseRouteWAM, normalize, denormalize


class SO101Tests(unittest.TestCase):
    def test_native_units_roundtrip(self):
        q=torch.tensor([[0,-100,100,27,-16,32]*2],dtype=torch.float32)
        torch.testing.assert_close(denormalize(normalize(q)),q)

    def test_world_and_action_gradients_without_core_updates(self):
        core=SparseRouteWAM(hidden=32,experts=4,top_k=2,use_wrist=True)
        model=SO101WAM(core,rank=8).train()
        v=torch.randn(2,5,2,32); s=torch.randn(2,5,12)*.1
        a=torch.randn(2,8,12)*.1; f=torch.randn(2,8,32)
        before={k:x.clone() for k,x in core.state_dict().items()}
        opt=torch.optim.Adam([x for x in model.parameters() if x.requires_grad],lr=.001)
        out=model(v,s); losses=model.losses(out,a,f,endpoint=True)
        losses['total'].backward()
        self.assertTrue(all(p.grad is None for p in core.parameters()))
        for component in (model.action_flow,model.world_adapter,model.world_feedback,model.state_adapter):
            self.assertTrue(any(x.grad is not None and x.grad.abs().sum()>0 for x in component.parameters()))
        opt.step()
        for key,value in core.state_dict().items(): self.assertTrue(torch.equal(value,before[key]))
        self.assertEqual(out['routes'].shape,(2,8,2))
        model.eval()
        with torch.no_grad():
            first=model.flow_prediction(model(v,s))
            second=model.flow_prediction(model(v,s))
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        self.assertEqual(first.shape,(2,8,12))

    def test_action_codec_cannot_collapse_targets(self):
        model=SO101WAM(SparseRouteWAM(hidden=32,experts=4,top_k=2,use_wrist=True),rank=8)
        a=torch.randn(3,8,12)
        torch.testing.assert_close(model.action_codec.decode(model.action_codec.encode(a)),a)
        self.assertTrue(all(not x.requires_grad for x in model.action_codec.parameters()))


if __name__=='__main__': unittest.main()
