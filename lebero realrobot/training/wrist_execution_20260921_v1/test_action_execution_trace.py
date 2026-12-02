import unittest
import numpy as np
from action_execution_trace import action_comparison, write_timing

class TraceTests(unittest.TestCase):
    def test_no_mutation_and_correct_residuals(self):
        raw=np.zeros((8,12));raw[0,9]=3;sent=np.zeros(12);sent[9]=.75
        q=np.zeros(12);old=np.ones(12)*.1
        before=[x.copy() for x in (raw,sent,q,old)]
        r=action_comparison(raw,sent,q,old)
        self.assertEqual(r['controller_correction'][9],-2.25)
        self.assertAlmostEqual(r['previous_goal_tracking_residual'][9],-.1)
        self.assertFalse(r['actual_command_conditioned_world_valid'])
        for a,b in zip(before,(raw,sent,q,old)):np.testing.assert_array_equal(a,b)
    def test_write_return_is_not_physical_completion(self):
        r=write_timing(10,10.02);self.assertAlmostEqual(r['host_write_duration_s'],.02)
        self.assertIn('not motor',r['delivery_semantics'])
        with self.assertRaises(ValueError):write_timing(11,10)
    def test_invalid_prediction_rejected(self):
        with self.assertRaises(ValueError):action_comparison(np.zeros((1,12)),np.zeros(12),np.zeros(12),np.zeros(12))

if __name__=='__main__':unittest.main()
