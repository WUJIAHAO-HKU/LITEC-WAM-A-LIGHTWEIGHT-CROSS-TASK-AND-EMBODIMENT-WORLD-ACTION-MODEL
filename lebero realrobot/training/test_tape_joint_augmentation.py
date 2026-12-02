import unittest
import numpy as np
import torch
from tape_joint_augmentation import camera_pools,joint_camera_batch,HardJointReplay
from tape_visual_variations import VARIANTS


class FakeData:
    c=2;h=2
    def __init__(self):
        self.appearance=dict(train_variants=[0,1],dev_variants=[2],episodes=[dict(
            visual=torch.arange(3*8*2*3).reshape(3,8,2,3).float(),
            spatial=torch.arange(3*8*2*3*4*4).reshape(3,8,2,3,4,4).half())])
    def batch(self,pairs):
        n=len(pairs)
        return (torch.zeros(n,2,2,3),torch.ones(n,2,12),torch.ones(n,dtype=torch.long),
                torch.full((n,2,12),7.),torch.zeros(n,2,2,3),torch.full((n,2,12),8.),torch.zeros(n,2,2,3,4,4))


class JointTests(unittest.TestCase):
    def test_labels_unchanged_and_camera_future_aligned(self):
        d=FakeData();pairs=[(0,2),(0,4)];clean=d.batch(pairs)
        batch=joint_camera_batch(d,pairs,[0,1],[1,0])
        for k in (1,2,3,5):torch.testing.assert_close(clean[k],batch[k])
        for j,(i,t) in enumerate(pairs):
            for camera,k in enumerate(([0,1],[1,0])[j]):
                ep=d.appearance['episodes'][i]
                torch.testing.assert_close(batch[0][j,:,camera],ep['visual'][k,t-1:t+1,camera])
                torch.testing.assert_close(batch[4][j,:,camera],ep['visual'][k,t+1:t+3,camera])
                torch.testing.assert_close(batch[6][j,:,camera],ep['spatial'][k,t-1:t+1,camera].float())
    def test_selection_leakage_rejected(self):
        with self.assertRaises(ValueError):joint_camera_batch(FakeData(),[(0,2)],[2],[0])
    def test_independent_training_camera_pools(self):
        a=dict(transforms=VARIANTS,train_variants=list(range(24)),dev_variants=list(range(24,30)))
        g,w=camera_pools(a)
        self.assertEqual(len(g),18);self.assertEqual(len(w),12)
        self.assertFalse(set(g+w)&set(a['dev_variants']))
    def test_hard_replay_bounded_and_refreshed(self):
        r=HardJointReplay(2);r.update([(0,1),(0,2),(0,3)],[0]*3,[1]*3,[1,3,2])
        self.assertEqual(len(r.records),2)
        r.update([(0,2)],[0],[1],[.1]);self.assertEqual(r.records[(0,2,0,1)],.1)
        self.assertEqual(len(r.sample(8,np.random.default_rng(1))),2)


if __name__=='__main__':unittest.main()
