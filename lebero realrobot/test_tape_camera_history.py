"""Timing regressions: synthetic camera payloads, no robot task-success claims."""
import unittest
from collections import deque
import numpy as np
from bimanual_recording import CameraWorker, CameraFrame
from tape_candidate_trial_adapter import CandidateTrialPolicy


class HistoryTests(unittest.TestCase):
    def test_worker_retains_intermediate_frames_without_retimestamping(self):
        w=CameraWorker(0,8,8,15,history_size=3)
        for i in range(5):w._history.append(CameraFrame(np.full((8,8,3),i,np.uint8),i*.05,i))
        frames=w.history_since(1,not_before=.1,not_after=.16)
        self.assertEqual([x.sequence for x in frames],[2,3])
        frames[0].frame[:]=99
        self.assertEqual(w._history[0].frame[0,0,0],2)
        self.assertEqual(frames[1].captured_monotonic,3*.05)

    def fixture(self, fill):
        # Last 5 control observations from the user's failed run (offset only).
        g=[1.390,1.531,1.671,1.796,1.890]
        w=[1.359,1.562,1.656,1.765,1.906]
        ts=[1.406,1.562,1.687,1.812,1.937]
        p=CandidateTrialPolicy.__new__(CandidateTrialPolicy)
        p.state_history=deque(( (float(t),[0]*12) for t in np.arange(1.3,1.938,.025)),maxlen=128)
        p.state_history.append((1.937,[0]*12))
        p.camera_history={r:deque(maxlen=64) for r in ('global','wrist')}
        image=np.ones((8,8,3),dtype=np.uint8)
        streams={r:sorted(set(src+([1.45,1.50,1.60,1.70,1.85] if fill else []))) for r,src in [('global',g),('wrist',w)]}
        history=[dict(host_sample_monotonic=t,camera={r:dict(sequence=streams[r].index(src[i]),received_monotonic=src[i]) for r,src in [('global',g),('wrist',w)]}) for i,t in enumerate(ts)]
        if fill:
            for r,stamps in streams.items():p.observe_camera_frames(r,[CameraFrame(image,t,i) for i,t in enumerate(stamps)])
        return p.history_buffer(history,{r:[image]*5 for r in streams})

    def test_actual_sparse_timestamps_reproduce_failure(self):
        with self.assertRaisesRegex(ValueError,'Historical camera gap'):
            self.fixture(False).aligned(1.937)

    def test_full_stream_allows_alignment_at_unchanged_threshold(self):
        plan=self.fixture(True).aligned(1.937)
        self.assertLess(max(r[0]*.094 for r in plan['timing']),.2)
        self.assertLess(max(r[3]*.094 for r in plan['timing']),.2)

    def test_camera_error_not_hidden_by_history(self):
        w=CameraWorker(0,8,8,15,history_size=3);w._error='lost'
        with self.assertRaisesRegex(RuntimeError,'lost'):w.history_since(-1,not_before=0,not_after=10)

if __name__=='__main__':unittest.main()
