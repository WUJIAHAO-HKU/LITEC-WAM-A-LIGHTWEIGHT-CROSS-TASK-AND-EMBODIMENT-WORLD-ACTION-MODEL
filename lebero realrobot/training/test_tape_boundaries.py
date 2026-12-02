import unittest
import torch
from repair_tape_boundaries import boundary_penalty, precision_loss, preserve_legal_predictions


class Tests(unittest.TestCase):
    def test_penalty_has_inward_gradient_without_modifying_actions(self):
        pred = torch.zeros(2,8,12)
        pred[0,1,2] = 1.003
        pred[1,0,7] = -1.004
        pred.requires_grad_(True)
        before = pred.detach().clone()
        loss = boundary_penalty(pred)
        loss.backward()
        self.assertTrue(torch.equal(pred.detach(),before))
        self.assertGreater(float(pred.grad[0,1,2]),0)
        self.assertLess(float(pred.grad[1,0,7]),0)

    def test_gripper_native_units_are_half_joint_units(self):
        joint = torch.zeros(1,8,12)
        grip = joint.clone()
        joint[0,0,0] = 1.01
        grip[0,0,5] = 1.02
        self.assertAlmostEqual(float(boundary_penalty(joint)),float(boundary_penalty(grip)),places=4)

    def test_legal_interior_has_zero_penalty(self):
        self.assertEqual(float(boundary_penalty(torch.full((2,8,12),.998))),0)

    def test_precision_identity(self):
        values = torch.rand(2,8,12)*2-1
        self.assertEqual(float(precision_loss(values,values)),0)

    def test_illegal_teacher_cannot_pull_prediction_outside_domain(self):
        teacher = torch.zeros(1,8,12)
        teacher[0,0,2] = 1.02
        pred = teacher.clone()
        pred[0,0,2] = .99
        pred.requires_grad_(True)
        preserve_legal_predictions(pred,teacher).backward()
        self.assertEqual(float(pred.grad[0,0,2]),0.)


if __name__=='__main__':
    unittest.main()
