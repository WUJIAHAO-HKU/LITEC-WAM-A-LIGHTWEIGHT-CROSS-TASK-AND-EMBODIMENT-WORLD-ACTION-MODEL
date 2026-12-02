import unittest
import torch
from training.tape_sequence_progress import progression_losses, progression_metrics


class SequenceTests(unittest.TestCase):
    def labels(self):
        full = torch.arange(9).float()[None, :, None].expand(2, 9, 12)*.01
        return full[:, :-1].clone(), full[:, 1:].clone()

    def test_exact_labels_zero_loss(self):
        y, n = self.labels()
        for v in progression_losses(y, n, y, n).values():
            self.assertEqual(float(v), 0.)

    def test_stationary_correct_not_forced_to_move(self):
        y = torch.zeros(2, 8, 12)
        for v in progression_losses(y, y, y, y).values():
            self.assertEqual(float(v), 0.)

    def test_restarting_plan_is_penalized(self):
        y, n = self.labels()
        loss = progression_losses(y, y, y, n)
        self.assertGreater(float(loss['replan']), 0)
        self.assertGreater(float(loss['overlap']), 0)

    def test_wrong_adjacent_episode_rejected(self):
        y, n = self.labels()
        with self.assertRaises(ValueError):
            progression_losses(y, n, y, n+.1)

    def test_gradients_reach_both_predictions(self):
        y, n = self.labels()
        p = (y+.02).requires_grad_(); q = (n-.02).requires_grad_()
        sum(progression_losses(p, q, y, n).values()).backward()
        self.assertTrue(torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all())
        self.assertGreater(float(p.grad.abs().sum()+q.grad.abs().sum()), 0)

    def test_metrics_exact(self):
        y, n = self.labels(); x = torch.cat((y[:1], n[:1]))
        r = progression_metrics(x, x, torch.tensor([0]), torch.tensor([1]))
        self.assertEqual(r['moving_sign_agreement'], 1.)
        self.assertEqual(r['adjacent_first_delta_mae'], 0.)


if __name__ == '__main__':
    unittest.main()
