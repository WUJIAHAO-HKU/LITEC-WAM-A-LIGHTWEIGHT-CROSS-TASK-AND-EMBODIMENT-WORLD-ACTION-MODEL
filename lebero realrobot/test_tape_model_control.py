import time
import unittest
import numpy as np
from tape_model_control import ProposalGuard, StopWatchdog
from test_tape_verified_stop import FakeBus


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(12); self.q[[5, 11]] = 50
        self.guard = ProposalGuard(self.q, {'max_command_gap': 2.})
        self.obs = [{'host_sample_monotonic': 1., 'camera': {
            r: {'received_monotonic': 1.} for r in ('global', 'wrist')}}]

    def test_bounded_proposal_is_not_replay(self):
        a = np.tile(self.q, (8, 1)); a[:, 2] += 3.; a[:, 5] -= 5.
        sent, _ = self.guard.propose(a, self.q, self.obs, 1.1)
        self.assertAlmostEqual(sent[2], .75)
        self.assertAlmostEqual(sent[5], 49.25)
        self.guard.commit(sent)
        self.assertTrue(np.array_equal(self.guard.last, sent))

    def test_reject_stale_late_chunk_nan_and_excursion(self):
        a = np.tile(self.q, (8, 1))
        with self.assertRaises(ValueError): self.guard.propose(a, self.q, self.obs, 1.3)
        for index, value in [((7, 0), 101), ((0, 0), 6.01), ((0, 1), np.nan)]:
            bad = a.copy(); bad[index] = value
            with self.assertRaises(ValueError): self.guard.propose(bad, self.q, self.obs, 1.1)

    def test_tracking_loss_rejected(self):
        q = self.q.copy(); q[3] = 3.1
        with self.assertRaises(ValueError):
            self.guard.propose(np.tile(q, (8, 1)), q, self.obs, 1.1)

    def test_expired_watchdog_stops_both_arms(self):
        buses = {'left': FakeBus(), 'right': FakeBus()}
        watch = StopWatchdog(buses, timeout=.01)
        watch.enable_attempted = True
        watch.thread.start()
        self.assertTrue(watch.abort.wait(.5))
        watch.finish()
        self.assertTrue(watch.report['all_torque_off_verified'])
        for bus in buses.values(): self.assertTrue(all(v == 0 for v in bus.torque.values()))

    def test_escape_when_unarmed_sends_no_writes(self):
        buses = {'left': FakeBus(), 'right': FakeBus()}
        watch = StopWatchdog(buses, key_pressed=lambda: True)
        watch.thread.start()
        self.assertTrue(watch.abort.wait(.5)); watch.finish()
        self.assertTrue(all(not bus.calls for bus in buses.values()))


if __name__ == '__main__': unittest.main()
