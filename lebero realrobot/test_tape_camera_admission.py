import unittest
from types import SimpleNamespace
from tape_observation_timing import wait_for_new_camera_pair

class Tests(unittest.TestCase):
    def test_async_streams_get_one_bounded_retry_without_older_inputs(self):
        now=[1.]
        schedules={'global':[(.96,1),(1.04,2),(1.10,3)],
                   'wrist':[(1.,1),(1.08,2)]}
        def snapshot(role):
            t,seq=max((t,s) for t,s in schedules[role] if t<=now[0])
            return SimpleNamespace(sequence=seq,captured_monotonic=t)
        cameras={r:SimpleNamespace(snapshot=lambda r=r:snapshot(r)) for r in schedules}
        frames,report=wait_for_new_camera_pair(cameras,{'global':0,'wrist':0},lambda:None,
            clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
        self.assertTrue(report['wait_extended_for_async_streams'])
        self.assertLess(report['wait_seconds'],.14)
        self.assertLessEqual(max(report['admission_ages_s'].values()),.035)
        self.assertEqual(frames['global'].captured_monotonic,1.10)

    def test_waits_for_new_packet_without_refreshing_old_one(self):
        now=[1.]
        def snap():
            return SimpleNamespace(sequence=2 if now[0]>=1.02 else 1,
                captured_monotonic=1.02 if now[0]>=1.02 else .98)
        cameras={r:SimpleNamespace(snapshot=snap) for r in ('global','wrist')}
        frames,report=wait_for_new_camera_pair(cameras,{'global':1,'wrist':1},lambda:None,
            clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
        self.assertEqual(frames['global'].sequence,2)
        self.assertEqual(frames['global'].captured_monotonic,1.02)
        self.assertGreaterEqual(report['wait_seconds'],.02)

    def test_frozen_stream_times_out(self):
        now=[1.]
        cameras={r:SimpleNamespace(snapshot=lambda:SimpleNamespace(sequence=1,captured_monotonic=.99)) for r in ('global','wrist')}
        with self.assertRaisesRegex(RuntimeError,'bounded wait'):
            wait_for_new_camera_pair(cameras,{'global':1,'wrist':1},lambda:None,
                clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))

    def test_async_retry_is_bounded_and_never_returns_old_pair(self):
        now=[1.]
        def snapshot(role):
            stamps=[.96,1.04,1.12] if role=='global' else [1.,1.08]
            seq,stamp=max((i+1,t) for i,t in enumerate(stamps) if t<=now[0])
            return SimpleNamespace(sequence=seq,captured_monotonic=stamp)
        cameras={r:SimpleNamespace(snapshot=lambda r=r:snapshot(r)) for r in ('global','wrist')}
        with self.assertRaisesRegex(RuntimeError,'after one async-stream retry'):
            wait_for_new_camera_pair(cameras,{'global':0,'wrist':0},lambda:None,
                clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
        self.assertLess(now[0]-1.,.143)

    def test_operator_stop_remains_active_during_extended_wait(self):
        now=[1.]
        def snapshot(role):
            stamps=[.96,1.04,1.12] if role=='global' else [1.,1.08]
            seq,stamp=max((i+1,t) for i,t in enumerate(stamps) if t<=now[0])
            return SimpleNamespace(sequence=seq,captured_monotonic=stamp)
        cameras={r:SimpleNamespace(snapshot=lambda r=r:snapshot(r)) for r in ('global','wrist')}
        def stop():
            if now[0]>=1.08:raise RuntimeError('operator stop')
        with self.assertRaisesRegex(RuntimeError,'operator stop'):
            wait_for_new_camera_pair(cameras,{'global':0,'wrist':0},stop,
                clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))

    def test_stale_and_operator_stop_are_not_ignored(self):
        cameras={r:SimpleNamespace(snapshot=lambda:SimpleNamespace(sequence=2,captured_monotonic=.8)) for r in ('global','wrist')}
        with self.assertRaisesRegex(RuntimeError,'stale'):
            wait_for_new_camera_pair(cameras,{'global':1,'wrist':1},lambda:None,clock=lambda:1.)
        def stop():raise RuntimeError('operator stop')
        with self.assertRaisesRegex(RuntimeError,'operator stop'):
            wait_for_new_camera_pair(cameras,{'global':1,'wrist':1},stop,clock=lambda:1.)

if __name__=='__main__':unittest.main()
