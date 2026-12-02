import unittest
from tape_observation_timing import validate_action_freshness


class ActionFreshnessTests(unittest.TestCase):
    def observations(self, global_time=10., wrist_time=10., state_time=10.02):
        return [{'host_sample_monotonic': state_time, 'camera': {
            'global': {'received_monotonic': global_time},
            'wrist': {'received_monotonic': wrist_time}}}]

    def test_fresh(self):
        self.assertAlmostEqual(validate_action_freshness(self.observations(), 10.1)['oldest_input_age_s'], .1)

    def test_inference_can_make_previously_fresh_input_stale(self):
        obs = self.observations()
        validate_action_freshness(obs, 10.03)
        with self.assertRaises(ValueError):
            validate_action_freshness(obs, 10.2)

    def test_old_camera_not_hidden_by_new_state(self):
        with self.assertRaises(ValueError):
            validate_action_freshness(self.observations(global_time=9.8), 10.05)

    def test_future_nonfinite_and_missing_views_rejected(self):
        for value in (float('nan'), float('inf'), 11.):
            with self.assertRaises(ValueError):
                validate_action_freshness(self.observations(wrist_time=value), 10.05)
        with self.assertRaises(ValueError):
            validate_action_freshness([], 10.05)


if __name__ == '__main__':
    unittest.main()
