import copy
import unittest
from tape_observation_timing import wait_for_sample,validate_live_history


def history(period=.094):
    return [{'host_sample_monotonic':10+i*period,
        'camera':{r:{'sequence':i+1,'received_monotonic':10+i*period-.015} for r in ('global','wrist')}} for i in range(5)]


class TimingTests(unittest.TestCase):
    def test_valid_receipts(self):
        h=history();self.assertAlmostEqual(validate_live_history(h,10.386)['target_period_s'],.094)

    def test_absolute_schedule_compensates_work(self):
        state=[10.];observed=[]
        def clock():return state[0]
        def sleep(t):state[0]+=t
        for i in range(5):
            wait_for_sample(10,i,clock=clock,sleep=sleep)
            observed.append(clock());state[0]+=.038  # serial + PNG work
        for i,t in enumerate(observed):self.assertAlmostEqual(t,10+i*.094)

    def test_old_additive_sleep_rejected(self):
        h=history(.132)
        with self.assertRaisesRegex(ValueError,'cadence'):validate_live_history(h,h[-1]['host_sample_monotonic']+.01)

    def test_duplicate_camera_rejected(self):
        h=history();h[3]['camera']['wrist']['sequence']=3
        with self.assertRaisesRegex(ValueError,'sequence'):validate_live_history(h,10.386)

    def test_stale_history_rejected(self):
        with self.assertRaisesRegex(ValueError,'stale'):validate_live_history(history(),11.)

    def test_bad_camera_clock_rejected(self):
        for when in (9.,float('nan'),10.5):
            h=history();h[-1]['camera']['global']['received_monotonic']=when
            with self.assertRaises(ValueError):validate_live_history(h,10.386)

    def test_missing_view_rejected(self):
        h=history();del h[0]['camera']['wrist']
        with self.assertRaises(ValueError):validate_live_history(h,10.386)


if __name__=='__main__':unittest.main()
