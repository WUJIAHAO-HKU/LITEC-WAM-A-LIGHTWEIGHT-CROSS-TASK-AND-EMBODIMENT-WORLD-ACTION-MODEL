"""Deterministic archived-timing regressions; no camera or serial imports."""
import unittest
from types import SimpleNamespace

from tape_observation_timing import wait_for_prearm_camera_pair, wait_for_new_camera_pair


class Tests(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        self.schedules = {
            'global': [(.984, 32), (1.094, 33)],
            'wrist': [(.984, 59), (1.017, 60), (1.050, 61), (1.083, 62)],
        }
        self.cameras = {r: SimpleNamespace(snapshot=lambda r=r: self.snapshot(r))
                        for r in self.schedules}

    def snapshot(self, role):
        stamp, sequence = max(p for p in self.schedules[role] if p[0] <= self.now)
        return SimpleNamespace(sequence=sequence, captured_monotonic=stamp)

    def sleep(self, dt):
        self.now += dt

    def wait(self, **kwargs):
        args = dict(deadline=4., armed=False, torque_enable_attempted=False,
                    clock=lambda: self.now, sleep=self.sleep)
        args.update(kwargs)
        return wait_for_prearm_camera_pair(
            self.cameras, {'global': 32, 'wrist': 59},
            args.pop('check_stop', lambda: None), **args)

    def test_logged_70ms_timeout_recovers_on_genuinely_new_pair(self):
        frames, report = self.wait()
        self.assertGreater(report['wait_seconds'], .07)
        self.assertLess(report['wait_seconds'], .14)
        self.assertEqual(frames['global'].sequence, 33)
        self.assertEqual(frames['global'].captured_monotonic, 1.094)
        self.assertLessEqual(max(report['admission_ages_s'].values()), .035)
        self.assertEqual(report['mode'], 'prearm_only')

    def test_active_policy_still_rejects_same_delay(self):
        with self.assertRaisesRegex(RuntimeError, 'bounded wait'):
            wait_for_new_camera_pair(self.cameras, {'global': 32, 'wrist': 59},
                lambda: None, clock=lambda: self.now, sleep=self.sleep)
        self.assertLess(self.now, 1.08)

    def test_armed_or_even_partial_enable_cannot_use_startup_wait(self):
        for flags in ({'armed': True}, {'torque_enable_attempted': True}):
            with self.assertRaisesRegex(RuntimeError, 'no torque enable attempt'):
                self.wait(**flags)
        self.assertEqual(self.now, 1.)

    def test_shared_deadline_not_reset_by_pair_wait(self):
        with self.assertRaisesRegex(RuntimeError, 'deadline reached'):
            self.wait(deadline=1.05)
        self.assertLess(self.now, 1.053)

    def test_expired_deadline_rejects_even_ready_pair(self):
        self.now = 1.094
        with self.assertRaisesRegex(RuntimeError, 'deadline reached'):
            self.wait(deadline=1.09)

    def test_no_matching_fresh_pair_never_returned(self):
        self.schedules['wrist'] = [(.984, 59), (1.04, 60)]
        with self.assertRaisesRegex(RuntimeError, 'bounded wait|stale'):
            self.wait()

    def test_stale_stream_still_fails_at_150ms(self):
        self.schedules['global'] = [(.90, 32)]
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            self.wait()
        self.assertLess(self.now, 1.06)

    def test_stop_during_longer_wait_propagates(self):
        def stop():
            if self.now >= 1.08:
                raise RuntimeError('operator stop')
        with self.assertRaisesRegex(RuntimeError, 'operator stop'):
            self.wait(check_stop=stop)

    def test_invalid_clock_and_reversed_sequence_rejected(self):
        self.schedules['global'] = [(.99, 31)]
        with self.assertRaisesRegex(RuntimeError, 'reversed'):
            self.wait()
        with self.assertRaisesRegex(ValueError, 'deadline'):
            self.wait(deadline=float('nan'))


if __name__ == '__main__':
    unittest.main()
