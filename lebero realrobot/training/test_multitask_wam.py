import unittest
import numpy as np
import torch
from so101_wam import SparseRouteWAM
from multitask_wam import MultiTaskWAM,ViewDecoder
from multitask_data import split_frames


class MultiTaskTests(unittest.TestCase):
    def test_purged_splits_have_no_frame_overlap(self):
        for n in (491,513,941):
            labels,splits=split_frames(n)
            covered={key:set(j for t in value for j in range(t-4,t+9)) for key,value in splits.items()}
            self.assertFalse(covered['train']&covered['dev'])
            self.assertFalse(covered['train']&covered['test'])
            self.assertFalse(covered['dev']&covered['test'])

    def test_action_conditioning_is_causal_and_core_frozen(self):
        model=MultiTaskWAM(SparseRouteWAM(hidden=32,experts=4,top_k=2,use_wrist=True),rank=8)
        # Nonzero residual weights so the causality test cannot pass on constant output.
        torch.nn.init.normal_(model.world_delta.up.weight,std=.01)
        visual=torch.randn(2,5,2,32); state=torch.randn(2,5,12)*.1
        task=torch.tensor([0,2]); action=torch.randn(2,8,12)*.1
        first=model.world(visual,state,task,action)
        different=action.clone(); different[:,4:]+=.2
        second=model.world(visual,state,task,different)
        torch.testing.assert_close(first['future'][:,:4],second['future'][:,:4])
        self.assertGreater((first['future'][:,4:]-second['future'][:,4:]).abs().max().item(),0)
        losses=model.objective(visual,state,task,action,torch.randn(2,8,2,32),torch.randn(2,8,12))
        losses['total'].backward()
        self.assertTrue(all(x.grad is None for x in model.backbone.parameters()))
        self.assertTrue(model.world_delta.up.weight.grad.abs().sum()>0)
        self.assertTrue(model.task_embedding.weight.grad.abs().sum()>0)

    def test_paired_future_uses_final_action(self):
        model=MultiTaskWAM(SparseRouteWAM(hidden=32,experts=4,top_k=2,use_wrist=True),rank=8).eval()
        v=torch.randn(2,5,2,32); s=torch.randn(2,5,12)*.1; t=torch.tensor([0,1])
        action,pair=model.paired_prediction(v,s,t)
        direct=model.world(v,s,t,action)
        torch.testing.assert_close(pair['future'],direct['future'])
        self.assertEqual(pair['future'].shape,(2,8,2,32))
        self.assertEqual(pair['next_state'].shape,(2,8,12))
        decoder=ViewDecoder(32)
        self.assertEqual(decoder.dual(pair['future'][:,0]).shape,(2,2,3,128,128))


if __name__=='__main__': unittest.main()
