"""Regression fixtures from the 20260921 17:37 log; never opens hardware."""
import unittest
import io,json
from types import SimpleNamespace
from tape_observation_timing import refresh_captures_at_anchor, DeliveryMissCounter
from tape_delivery import observation_deadline, PAIR_RESERVE_S
from tape_cycle_log import CycleLog


def frame(sequence, stamp):
    return SimpleNamespace(sequence=sequence,captured_monotonic=stamp,frame=object())


class PipelineTests(unittest.TestCase):
    def test_recorded_frame20_uses_real_new_wrist_not_old_snapshot(self):
        captures={'global':frame(72,479110.171),'wrist':frame(88,479110.125)}
        new=frame(89,479110.171)
        selected=refresh_captures_at_anchor(captures,{'wrist':[new]},479110.171)
        self.assertIs(selected['wrist'],new)
        self.assertEqual(captures['wrist'].sequence,88)  # does not mutate history
        obs=dict(host_sample_monotonic=479110.171,camera={
            r:dict(received_monotonic=f.captured_monotonic) for r,f in selected.items()})
        # Original tick deferred with 41ms; consistent packets give 87ms
        # at the SAME recorded dispatch time, without changing a threshold.
        self.assertAlmostEqual(observation_deadline([obs])-479110.234,.087)
        self.assertGreater(observation_deadline([obs])-479110.234,PAIR_RESERVE_S)

    def test_no_future_frame_or_retimestamp(self):
        captures={r:frame(1,10.) for r in ('global','wrist')}
        selected=refresh_captures_at_anchor(captures,{'wrist':[frame(2,10.02)]},10.01)
        self.assertIs(selected['wrist'],captures['wrist'])
        self.assertEqual(selected['wrist'].captured_monotonic,10.)

    def test_stale_missing_stream_still_rejected(self):
        captures={r:frame(1,10.) for r in ('global','wrist')}
        with self.assertRaisesRegex(ValueError,'too old'):
            refresh_captures_at_anchor(captures,{'wrist':[frame(2,10.2)]},10.2)

    def test_delivery_failure_counted_once_per_cycle(self):
        counter=DeliveryMissCounter()
        self.assertEqual(counter.missed(12),1)
        self.assertEqual(counter.missed(12),1)
        self.assertEqual(counter.missed(13),2)
        counter.delivered()
        self.assertEqual(counter.missed(14),1)

    def test_no_disk_io_during_cycle_and_real_event_time_preserved(self):
        stream=io.StringIO();now=[10.]
        log=CycleLog(stream,clock=lambda:now[0])
        log.begin_cycle();log.save({'event':'prediction'})
        self.assertEqual(stream.getvalue(),'')
        now[0]=11.;log.flush()
        self.assertEqual(json.loads(stream.getvalue())['logged_monotonic'],10.)

    def test_full_log_buffer_fails_not_silently_drops(self):
        log=CycleLog(io.StringIO(),capacity=1)
        log.begin_cycle();log.save({'event':'one'})
        with self.assertRaisesRegex(RuntimeError,'buffer full'):
            log.save({'event':'two'})
        self.assertEqual(len(log.pending),1)


if __name__=='__main__':unittest.main()
