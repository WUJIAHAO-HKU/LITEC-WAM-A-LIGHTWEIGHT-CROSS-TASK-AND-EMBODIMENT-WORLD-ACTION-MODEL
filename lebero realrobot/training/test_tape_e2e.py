import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from tape_e2e import trainable_groups, encode_rgb, task_pairs, phase_sample, augment_views


class Tests(unittest.TestCase):
    def model(self):
        m = nn.Module()
        m.base = nn.Module()
        m.base.backbone = nn.Module()
        for name in ('visual', 'view_fusion', 'temporal', 'dynamics', 'frame_decoder'):
            setattr(m.base.backbone, name, nn.Linear(4, 4))
        m.base.backbone.step_embedding = nn.Parameter(torch.zeros(8, 4))
        m.base.action_flow = nn.Linear(4, 4)
        m.base.action_codec = nn.Linear(4, 4)
        m.base.world_adapter = nn.Linear(4, 4)
        m.adapter = nn.Linear(4, 4)
        return m

    def test_active_components_unfrozen_no_unused_parameters(self):
        m = self.model()
        groups = trainable_groups(m)
        self.assertEqual({g['name'] for g in groups}, {'visual', 'temporal_fusion', 'dynamics', 'action_context'})
        self.assertTrue(m.base.backbone.visual.weight.requires_grad)
        self.assertTrue(m.base.backbone.dynamics.weight.requires_grad)
        self.assertTrue(m.base.action_flow.weight.requires_grad)
        self.assertFalse(m.base.backbone.frame_decoder.weight.requires_grad)
        self.assertFalse(m.base.action_codec.weight.requires_grad)
        parameters = [id(p) for g in groups for p in g['params']]
        self.assertEqual(len(parameters), len(set(parameters)))

    def test_training_window_cannot_reach_reset_tail(self):
        ep = [{'recording': 'a'}]
        review = {'episodes': {'a': {'stop_exclusive': 100}}}
        self.assertEqual(task_pairs([(0, 91), (0, 92), (0, 99)], ep, review, 8), [(0, 91)])

    def test_phase_sampling_never_escapes_train_pool(self):
        buckets = {0: {'all': [(0, 1), (0, 2)], 'interaction': [(0, 1)], 'transition': []},
                   1: {'all': [(1, 3)], 'interaction': [], 'transition': [(1, 3)]}}
        pairs = phase_sample(buckets, 100, np.random.default_rng(0))
        self.assertEqual(len(pairs), 100)
        self.assertTrue(set(pairs) <= {(0, 1), (0, 2), (1, 3)})
        self.assertEqual({i for i, _ in pairs}, {0, 1})

    def test_augmentation_preserves_history_consistency_and_input(self):
        rgb = torch.randint(0, 256, (2, 1, 2, 3, 64, 64), dtype=torch.uint8).expand(-1, 5, -1, -1, -1, -1).clone()
        before = rgb.clone()
        changed = augment_views(rgb, np.random.default_rng(1))
        self.assertEqual(changed.shape, rgb.shape)
        self.assertTrue(torch.equal(rgb, before))
        self.assertTrue(torch.equal(changed[:, 0], changed[:, 4]))
        self.assertGreaterEqual(float(changed.min()), 0.)
        self.assertLessEqual(float(changed.max()), 255.)


if __name__ == '__main__':
    unittest.main()
