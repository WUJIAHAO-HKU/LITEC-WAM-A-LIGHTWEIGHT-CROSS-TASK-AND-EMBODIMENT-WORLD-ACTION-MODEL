import unittest
import torch
from train_distinct_future_feedback import protected_action_loss,measure,cross_episode_donors,selection


class ObjectiveTests(unittest.TestCase):
    def test_per_joint_regression_not_hidden_by_average(self):
        target=torch.zeros(4,8,12);baseline=torch.ones_like(target)*.01
        pred=baseline.clone();pred[:,:,0]=.02;pred[:,:,1:]=0
        self.assertLess(float(pred.abs().mean()),float(baseline.abs().mean()))
        _,penalty=protected_action_loss(pred,target,baseline,8.,3.)
        self.assertGreater(float(penalty),0.)

    def test_baseline_zero_penalty(self):
        baseline=torch.randn(4,8,12);target=torch.randn_like(baseline)
        _,penalty=protected_action_loss(baseline,target,baseline,8.,3.)
        self.assertEqual(float(penalty),0.)

    def test_first_step_receives_greater_gradient(self):
        pred=torch.ones(4,8,12,requires_grad=True);target=torch.zeros_like(pred)
        loss,_=protected_action_loss(pred,target,pred.detach(),8.,0.)
        loss.backward();self.assertGreater(float(pred.grad[:,0].abs().mean()),float(pred.grad[:,1].abs().mean()))

    def test_cross_episode_donors_reproducible_and_different(self):
        c=dict(episode=torch.tensor([0,0,1,1,2,2,3,3]),descriptor=torch.zeros(8,10))
        donors=cross_episode_donors(c,945)
        self.assertTrue(torch.equal(donors,cross_episode_donors(c,945)))
        self.assertTrue(bool((c['episode'][donors]!=c['episode']).all()))

    def test_measure_joint_and_horizon_dimensions(self):
        pred=torch.ones(4,8,12)*.01;c={'target':torch.zeros_like(pred)}
        m=measure(pred,c)
        self.assertEqual(len(m['first_joint_mae']),12)
        self.assertEqual(len(m['chunk_joint_mae']),12)
        self.assertEqual(len(m['horizon_mae']),8)


if __name__=='__main__':unittest.main()
