"""CPU-only tests for saved-scene diagnostics; no camera or motor access."""
import unittest
import numpy as np
from audit_tape_saved_scene import displacement


class DisplacementTests(unittest.TestCase):
    def test_stationary_is_not_labelled_success(self):
        states = np.zeros((5, 12), dtype=np.float32)
        result = displacement(np.zeros((8, 12), dtype=np.float32), states)
        self.assertEqual(result['max_first_displacement_native'], 0.)
        self.assertNotIn('success', result)
        self.assertNotIn('action_error', result)

    def test_first_step_and_later_chunk_are_distinct(self):
        states = np.full((5, 12), 20., dtype=np.float32)
        actions = np.full((8, 12), 20., dtype=np.float32)
        actions[0, 8] = 10.
        actions[7, 3] = 45.
        result = displacement(actions, states)
        self.assertEqual(result['max_first_displacement_native'], 10.)
        self.assertEqual(result['max_chunk_displacement_native'], 25.)
        self.assertEqual(result['right_elbow_first_delta_native'], -10.)


if __name__ == '__main__':
    unittest.main()
