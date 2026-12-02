import unittest
import numpy as np
import torch
from tape_visual_augmentation import transform,draw_spec
from train_tape_robust import RobustData


class VisualRobustnessTests(unittest.TestCase):
    def test_sampler_excludes_heldout_episode(self):
        data=RobustData.__new__(RobustData)
        data.c=5;data.h=8
        data.episodes=[{'state':torch.zeros(24,12)} for _ in range(3)]
        data.important=[[8,9] for _ in range(3)]
        data.augment=[{'train':torch.zeros(3,24,2,3)} for _ in range(3)]
        data.augmented_batch=lambda pairs,variants,split:(pairs,variants,split)
        pairs,variants,split=data.sample_training([0,2],256,np.random.default_rng(8),True)
        self.assertEqual({i for i,_ in pairs},{0,2})
        self.assertTrue(all(v in (-1,0,1,2) for v in variants))
        self.assertEqual(split,'train')

    def test_identity_transform_and_temporal_consistency(self):
        rgb=np.random.default_rng(3).integers(0,256,(64,64,3),dtype=np.uint8)
        identity={'angle':0.,'scale':1.,'dx':0.,'dy':0.,'brightness':1.,'contrast':1.,'gamma':1.,'color':[1,1,1],'blur':0.}
        np.testing.assert_array_equal(transform(rgb,identity),rgb)
        spec=draw_spec(np.random.default_rng(4))
        np.testing.assert_array_equal(transform(rgb,spec),transform(rgb,spec))
        self.assertFalse(np.array_equal(transform(rgb,spec),rgb))

    def test_augmented_history_future_same_variant_and_labels_unchanged(self):
        data=RobustData.__new__(RobustData)
        data.c=5;data.h=8;data.device=torch.device('cpu')
        ep={'task_id':1,'visual':torch.zeros(24,2,3),
            'state':torch.arange(24*12).reshape(24,12).float()/1000,
            'action':torch.arange(24*12).reshape(24,12).float()/1000}
        data.episodes=[ep]
        features=torch.arange(24).float()[:,None,None].expand(24,2,3)
        data.augment=[{'train':torch.stack([features,features+100]),'validation':torch.stack([features+200])}]
        v,s,t,a,f,q=data.augmented_batch([(0,8)],[1],'train')
        torch.testing.assert_close(v[0,:,0,0],torch.arange(4,9).float()+100)
        torch.testing.assert_close(f[0,:,0,0],torch.arange(9,17).float()+100)
        torch.testing.assert_close(a[0],ep['action'][8:16])
        torch.testing.assert_close(q[0],ep['state'][9:17])
        self.assertEqual(ep['visual'].abs().sum(),0)
        raw=data.augmented_batch([(0,8)],[-1],'validation')
        self.assertEqual(raw[0].abs().sum(),0)


if __name__=='__main__':unittest.main()
