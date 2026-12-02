import unittest
import numpy as np
from collections import deque
from tape_candidate_trial_adapter import SmallMotionGuard, CandidateTrialPolicy


class StateHistoryTests(unittest.TestCase):
    def test_history_keeps_original_measurement_time_and_pose_copy(self):
        p=CandidateTrialPolicy.__new__(CandidateTrialPolicy);p.state_history=deque(maxlen=128)
        q=np.zeros(12);q[[5,11]]=50
        p.observe_state(1.,q);q[0]=3
        self.assertEqual(p.state_history[0][0],1.)
        self.assertEqual(p.state_history[0][1][0],0.)
        p.observe_state(1.,q)
        self.assertEqual(len(p.state_history),1)
        with self.assertRaises(ValueError):p.observe_state(.99,q)


class SmallMotionTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(12); self.q[[5,11]] = 50.
        self.obs = [{'host_sample_monotonic':1., 'camera':{
            r:{'received_monotonic':1.} for r in ('global','wrist')}}]
        self.guard = SmallMotionGuard(self.q, {'max_command_gap':2.})

    def test_small_step_and_total_bounds(self):
        action = np.tile(self.q, (8,1)); action[:,0] += 4.
        measured = self.q.copy()
        for _ in range(20):
            sent, _ = self.guard.propose(action, measured, self.obs, 1.05)
            self.assertLessEqual(float(np.max(np.abs(sent-measured))), .200001)
            self.assertLessEqual(float(np.max(np.abs(sent-self.q))), 1.500001)
            self.guard.commit(sent); measured = sent

    def test_reject_excursion_tracking_and_raw_domain(self):
        action = np.tile(self.q, (8,1))
        for displacement in (1.01, 1.51):
            measured = self.q.copy(); measured[0] += displacement
            with self.assertRaises(ValueError): self.guard.propose(action, measured, self.obs, 1.05)
        action[-1,0] = 101.
        with self.assertRaises(ValueError): self.guard.propose(action, self.q, self.obs, 1.05)

    def test_stationary_joint_holds_without_accumulating_target(self):
        action=np.tile(self.q,(8,1));action[:,2]+=4
        for _ in range(5):
            sent,_=self.guard.propose(action,self.q,self.obs,1.05);self.guard.commit(sent)
        self.assertAlmostEqual(self.guard.last[2],.9)
        for _ in range(10):
            sent,_=self.guard.propose(action,self.q,self.obs,1.06)
            np.testing.assert_array_equal(sent,self.guard.last)
            self.assertEqual(self.guard.tracking_status['mode'],'hold_previous_goal')
        fresh=[{'host_sample_monotonic':2.,'camera':{r:{'received_monotonic':2.} for r in ('global','wrist')}}]
        with self.assertRaisesRegex(ValueError,'did not settle'):
            self.guard.propose(action,self.q,fresh,2.)

    def test_following_catches_up_then_advancement_resumes(self):
        action=np.tile(self.q,(8,1));action[:,2]+=4
        self.guard.last[2]=.9
        self.guard.propose(action,self.q,self.obs,1.05)
        measured=self.q.copy();measured[2]=.5
        sent,_=self.guard.propose(action,measured,self.obs,1.06)
        self.assertGreater(sent[2],.9)
        self.assertLessEqual(sent[2]-.9,.200001)
        self.assertEqual(self.guard.tracking_status['mode'],'advance')

    def test_roundoff_at_one_unit_does_not_trigger_false_stop(self):
        action=np.tile(self.q,(8,1));action[:,2]+=4
        self.guard.last[2]=1.0000000000000142
        sent,_=self.guard.propose(action,self.q,self.obs,1.05)
        self.assertEqual(self.guard.tracking_status['mode'],'hold_previous_goal')
        self.assertEqual(sent[2],self.guard.last[2])

    def test_holding_does_not_bypass_raw_action_validation(self):
        action=np.tile(self.q,(8,1))
        self.guard.last[2]=.9
        self.guard.propose(action,self.q,self.obs,1.05)
        action[-1,0]=101.
        with self.assertRaises(ValueError):
            self.guard.propose(action,self.q,self.obs,1.06)

    def test_holding_does_not_bypass_stale_observation_check(self):
        action=np.tile(self.q,(8,1))
        self.guard.last[2]=.9
        self.guard.propose(action,self.q,self.obs,1.05)
        with self.assertRaises(ValueError):
            self.guard.propose(action,self.q,self.obs,1.5)

    def test_measured_breakaway_and_residual_do_not_deadlock(self):
        action=np.tile(self.q,(8,1));action[:,0]+=4
        measured=self.q.copy()
        for _ in range(20):
            sent,_=self.guard.propose(action,measured,self.obs,1.05)
            self.assertLessEqual(abs(sent[0]-measured[0]),.900001)
            self.guard.commit(sent)
            # Regression fixture based on the bounded base-joint probe.
            # This is a synthetic actuator response, not task-success evidence.
            if sent[0]-measured[0]>=.79:
                measured[0]=sent[0]-.67
        self.assertAlmostEqual(self.guard.last[0],1.5)
        self.assertGreater(measured[0],.7)

if __name__ == '__main__': unittest.main()
