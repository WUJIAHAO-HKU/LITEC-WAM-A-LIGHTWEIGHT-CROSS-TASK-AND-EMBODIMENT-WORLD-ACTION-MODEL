import unittest
from test_doubles import Double
from tape_prearm_history import PrearmHistoryGate
from tape_time_alignment import TimestampHistoryBuffer, HistoricalContextNotReady


def buffer_with_gap():
    # Exact offsets from 19:06 failed run: the oldest grid slot is -376 ms,
    # nearest preceding state -500 ms; -375 ms is in its future and forbidden.
    buffer=TimestampHistoryBuffer()
    for delta in (-.5,-.375,-.360,-.313,-.266,-.219,-.188,-.141,-.094,-.047,0.):
        buffer.add_state(10.+delta,[0.]*12)
    for role in ('global','wrist'):
        for i in range(12):
            buffer.add_camera(role,i,9.45+i*.05,None)
    return buffer


class PrearmHistoryTests(unittest.TestCase):
    def test_exact_124ms_gap_waits_without_retiming(self):
        b=buffer_with_gap();before=[s.copy() for s in b.states]
        with self.assertRaises(HistoricalContextNotReady): b.aligned(10.)
        gate=PrearmHistoryGate(9.5)
        result=gate.check(b,10.,armed=False)
        self.assertFalse(result['ready'])
        self.assertEqual(result['reason'],'Missing fresh causal joint observation')
        self.assertEqual(b.states,before)
        # Real NEW sample moves the historical grid beyond the startup gap.
        b.add_state(10.047,[0.]*12)
        for role in ('global','wrist'): b.add_camera(role,12,10.047,None)
        self.assertTrue(gate.check(b,10.047,armed=False)['ready'])

    def test_deadline_cannot_extend_by_repeated_calls(self):
        gate=PrearmHistoryGate(7.01)
        self.assertFalse(gate.check(buffer_with_gap(),10.,armed=False)['ready'])
        with self.assertRaisesRegex(RuntimeError,'within 3 seconds'):
            gate.check(buffer_with_gap(),10.02,armed=False)

    def test_armed_never_waits(self):
        with self.assertRaisesRegex(RuntimeError,'torque enabled'):
            PrearmHistoryGate(9.5).check(buffer_with_gap(),10.,armed=True)

    def test_stale_latest_camera_not_treated_as_history_warmup(self):
        b=buffer_with_gap()
        b.cameras['global']=b.cameras['global'][:7]
        with self.assertRaisesRegex(ValueError,'too old'):
            PrearmHistoryGate(9.5).check(b,10.,armed=False)

    def test_reversed_timestamps_not_retried(self):
        b=buffer_with_gap();b.states[1]['time']=9.4
        with self.assertRaisesRegex(ValueError,'strictly increase'):
            PrearmHistoryGate(9.5).check(b,10.,armed=False)

    def test_unrelated_errors_propagate(self):
        b=buffer_with_gap();b.aligned=Double(side_effect=ValueError('Invalid model state'))
        with self.assertRaisesRegex(ValueError,'Invalid model state'):
            PrearmHistoryGate(9.5).check(b,10.,armed=False)

    def test_latest_stale_state_not_retried(self):
        with self.assertRaisesRegex(ValueError,'too old'):
            PrearmHistoryGate(9.5).check(buffer_with_gap(),10.2,armed=False)


if __name__=='__main__': unittest.main()
