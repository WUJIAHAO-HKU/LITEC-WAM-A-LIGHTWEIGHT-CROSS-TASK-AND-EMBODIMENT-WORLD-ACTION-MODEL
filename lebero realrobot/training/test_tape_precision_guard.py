import unittest
import torch
from tape_precision_guard import precision_gate, protected_gradients, regression_penalty, METRICS


class PrecisionTests(unittest.TestCase):
    def baseline(self):return {'full':{'a':{'windows':5,**{k:.25 for k in METRICS}}}}

    def test_exact_preservation_passes(self):
        self.assertTrue(precision_gate(self.baseline(),self.baseline())['passed'])

    def test_one_joint_metric_regression_not_hidden_by_average(self):
        a=self.baseline();b=self.baseline();b['full']['a']['gripper_mae']=.3
        b['full']['a']['action_mae']=.1
        self.assertFalse(precision_gate(a,b)['passed'])

    def test_protocol_and_window_changes_rejected(self):
        a=self.baseline();b=self.baseline();b['full']['a']['windows']=4
        with self.assertRaises(ValueError):precision_gate(a,b)
        with self.assertRaises(ValueError):precision_gate(a,{})

    def test_nan_rejected(self):
        b=self.baseline();b['full']['a']['first_mae']=float('nan')
        with self.assertRaises(ValueError):precision_gate(self.baseline(),b)

    def test_empty_evaluation_is_never_a_pass(self):
        with self.assertRaises(ValueError):precision_gate({}, {})
        with self.assertRaises(ValueError):precision_gate({'full':{}}, {'full':{}})
        b=self.baseline();b['full']['a']['windows']=0
        with self.assertRaises(ValueError):precision_gate(b,b)

    def test_conflicting_component_removed_and_capped(self):
        g,s=protected_gradients([torch.tensor([1.,0.])],[torch.tensor([-10.,100.])])
        torch.testing.assert_close(g[0],torch.tensor([1.,1.]))
        self.assertGreaterEqual(s['dot_after'],0)

    def test_unused_and_zero_clean_gradients(self):
        g,_=protected_gradients([None,torch.zeros(2)],[None,torch.ones(2)])
        self.assertIsNone(g[0]);torch.testing.assert_close(g[1],torch.zeros(2))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):protected_gradients([torch.ones(2)],[torch.full((2,),float('nan'))])

    def test_retention_does_not_penalize_correcting_teacher(self):
        target=torch.tensor([0.,1.]);reference=torch.tensor([2.,3.])
        self.assertEqual(float(regression_penalty(target,target,reference)),0.)
        worse=torch.tensor([3.,4.],requires_grad=True)
        loss=regression_penalty(worse,target,reference)
        self.assertEqual(float(loss),1.);loss.backward()
        self.assertTrue(torch.all(worse.grad>0))


if __name__=='__main__':unittest.main()
