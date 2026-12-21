import unittest
import torch
from diagnose_oracle_future import describe_sources
from spatial_future_feedback import ActionResidualFutureFeedback


class OracleSeparationTests(unittest.TestCase):
    def test_oracle_change_does_not_leak_into_predicted_or_current(self):
        current=torch.randn(3,2,16,4)
        pred=torch.randn(3,8,2,16,4);teacher=torch.randn_like(pred);observed=torch.randn_like(pred)
        a=describe_sources(ActionResidualFutureFeedback,current,pred,teacher,observed)
        b=describe_sources(ActionResidualFutureFeedback,current,pred,teacher,observed+2)
        for k in ('predicted','teacher_action_predicted','current_observation'):
            torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
        self.assertFalse(torch.equal(a['oracle_observed'],b['oracle_observed']))

    def test_all_descriptors_same_shape(self):
        current=torch.randn(3,2,16,4);future=torch.randn(3,8,2,16,4)
        sources=describe_sources(ActionResidualFutureFeedback,current,future,future,future)
        self.assertEqual({tuple(x.shape) for x in sources.values()},{(3,384)})

    def test_identical_forecasts_give_identical_descriptors(self):
        current=torch.randn(3,2,16,4);future=torch.randn(3,8,2,16,4)
        sources=describe_sources(ActionResidualFutureFeedback,current,future,future,future)
        torch.testing.assert_close(sources['predicted'],sources['oracle_observed'],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
