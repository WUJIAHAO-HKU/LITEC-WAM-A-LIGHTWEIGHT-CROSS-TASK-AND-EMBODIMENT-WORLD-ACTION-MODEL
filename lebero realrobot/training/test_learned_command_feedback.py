import unittest
from types import SimpleNamespace
import torch
from learned_command_feedback import LearnedCommandFeedback, feedback_features


class Tests(unittest.TestCase):
    def test_zero_output_identity_and_gradient(self):
        torch.manual_seed(1)
        frozen = torch.nn.Linear(7, 12).requires_grad_(False)
        policy = SimpleNamespace(base=SimpleNamespace(flow_prediction=lambda out: frozen(out['condition'])[:, None] + out['current']))
        adapter = LearnedCommandFeedback(19, 7)
        features = torch.randn(4, 19)
        condition = torch.randn(4, 7)
        current = torch.randn(4, 1, 12)
        pred = adapter.action(policy, condition, current, features)
        base = adapter.action(policy, condition, current, features, enabled=False)
        self.assertTrue(torch.equal(pred, base))
        pred.square().mean().backward()
        self.assertGreater(float(adapter.net[-1].weight.grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))

    def test_feature_definition(self):
        out = dict(condition=torch.ones(2, 7), future=torch.zeros(2, 8, 2, 7))
        future = dict(future=torch.ones(2, 8, 2, 7) * 2)
        x = feedback_features(out, future, torch.zeros(2, 5, 12), torch.zeros(2, 5, 7))
        self.assertEqual(x.shape, (2, 68))
        self.assertTrue(torch.equal(x[:, :14], torch.ones(2, 14) * 2))

    def test_bound_after_training_and_disable(self):
        m = LearnedCommandFeedback(4, 7)
        with torch.no_grad():
            m.net[-1].bias.fill_(100.)
        self.assertLessEqual(float(m(torch.randn(3, 4)).abs().max()), .100001)

    def test_gated_future_zero_ablation_after_training(self):
        m = LearnedCommandFeedback(22, 7, rank=4, architecture='gated_future')
        x = torch.randn(3, 22)
        self.assertTrue(torch.equal(m(x), torch.zeros(3, 7)))
        with torch.no_grad():
            m.output.weight.normal_()
            m.mean.normal_()
        self.assertGreater(float(m(x).abs().sum()), 0.)
        x[:, :14] = 0
        self.assertTrue(torch.equal(m(x), torch.zeros(3, 7)))


if __name__ == '__main__':
    unittest.main()
