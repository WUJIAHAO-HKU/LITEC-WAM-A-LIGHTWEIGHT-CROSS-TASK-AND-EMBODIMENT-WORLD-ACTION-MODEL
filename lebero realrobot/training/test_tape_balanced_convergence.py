import unittest
import numpy as np
from train_tape_balanced_convergence import phase_bucket, balanced_pairs, selection_objective


class BalancedTrainingTests(unittest.TestCase):
    def test_mixed_not_silently_classed_as_closing(self):
        self.assertEqual(phase_bucket('left_closing+right_opening'), 'mixed_gripper')
        self.assertEqual(phase_bucket('left_closing+right_closing'), 'closing')
        self.assertEqual(phase_bucket('right_opening'), 'opening')

    def test_balanced_and_no_unknown_samples(self):
        groups = {'holding':[0], 'arm_moving':[1,2], 'opening':[3], 'closing':[4], 'empty':[]}
        result = balanced_pairs(groups, 32, np.random.default_rng(2))
        self.assertEqual(len(result), 32)
        self.assertEqual(result.count(0), 8)
        self.assertEqual(result.count(3), 8)
        self.assertEqual(result.count(4), 8)
        self.assertEqual(result.count(1)+result.count(2), 8)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            balanced_pairs({}, 32, np.random.default_rng(2))

    def test_regression_penalized_even_with_same_score(self):
        b = dict(score=1., action_mae=.2, first_mae=.2, gripper_mae=.2, first_joint_mae=[.2]*12,
                 phase={'holding':{'first_mae':.2}, 'arm_moving':{'first_mae':.2}})
        worse = dict(b, first_joint_mae=[.2]*9+[.3]+[.2]*2)
        self.assertGreater(selection_objective({'a':worse}, {'a':b}, {'a':b}),
                           selection_objective({'a':b}, {'a':b}, {'a':b}))


if __name__ == '__main__':
    unittest.main()
