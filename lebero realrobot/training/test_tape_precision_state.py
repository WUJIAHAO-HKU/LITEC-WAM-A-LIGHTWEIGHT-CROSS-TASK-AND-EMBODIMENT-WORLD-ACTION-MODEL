import copy
import unittest

import numpy as np
import torch

from tape_precision_state import ActionPlateau, capture_rng, restore_rng


class PrecisionStateTests(unittest.TestCase):
    def test_loss_improvement_does_not_prevent_lr_reduction(self):
        s = ActionPlateau(patience=2)
        s.update(0, (0, .5), 1.)
        s.update(1000, (0, .51), .8)
        d = s.update(2000, (0, .52), .6)
        self.assertTrue(d['lr_reduced'])
        self.assertEqual(s.lr, 1.5e-6)
        self.assertFalse(d['plateau_stop'])

    def test_worse_rejection_count_is_not_progress(self):
        s = ActionPlateau(patience=1)
        s.update(0, (0, 1.), 1.)
        self.assertTrue(s.update(1, (1, .1), .5)['lr_reduced'])

    def test_plateau_requires_both_action_and_loss_after_reductions(self):
        s = ActionPlateau(patience=1, min_steps=3)
        s.update(0, (0, .5), 1.)
        self.assertFalse(s.update(1, (0, .5), 1.)['plateau_stop'])
        self.assertFalse(s.update(2, (0, .5), 1.)['plateau_stop'])
        self.assertTrue(s.update(3, (0, .5), 1.)['plateau_stop'])
        restored = ActionPlateau(**s.state_dict())
        self.assertEqual(restored.state_dict(), s.state_dict())

    def test_optimizer_and_rng_restore_next_update(self):
        torch.manual_seed(11)
        rng = np.random.default_rng(11)
        model = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-6)

        def update(m, o):
            x = torch.randn(4, 3)+float(rng.random())
            y = torch.randn(4, 2)
            o.zero_grad()
            (m(x)-y).square().mean().backward()
            o.step()

        update(model, opt)
        model_state = copy.deepcopy(model.state_dict())
        optimizer_state = copy.deepcopy(opt.state_dict())
        random_state = capture_rng(rng)
        update(model, opt)
        expected = copy.deepcopy(model.state_dict())
        resumed = torch.nn.Linear(3, 2)
        resumed.load_state_dict(model_state)
        resumed_opt = torch.optim.AdamW(resumed.parameters(), lr=1.)
        resumed_opt.load_state_dict(optimizer_state)
        restore_rng(random_state, rng)
        update(resumed, resumed_opt)
        for k, v in resumed.state_dict().items():
            self.assertTrue(torch.equal(v, expected[k]))
        self.assertEqual(resumed_opt.param_groups[0]['lr'], 3e-6)


if __name__ == '__main__':
    unittest.main()
