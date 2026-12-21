import unittest
from test_doubles import Double, reset_calls
import numpy as np
from direct_goal_execution import write_bimanual_goals
from tape_direct_control import DirectModelGoalGuard
from tape_verified_stop import SIDES,JOINTS


class DirectControlTests(unittest.TestCase):
    def setUp(self):
        self.q=np.zeros(12);self.q[[5,11]]=50.
        self.profile=dict(schema='teleop_direct_admission_v1',initial_reference=self.q.tolist(),
                          initial_tolerance=8.,goal_gap_limit=[12.]*12,goal_step_limit=[6.]*12)
        self.guard=DirectModelGoalGuard(self.q,dict(max_command_gap=2.),self.profile)

    def obs(self,t):
        return [dict(host_sample_monotonic=t,camera={r:dict(received_monotonic=t) for r in ('global','wrist')})]

    def test_legal_body_goal_is_not_shrunk(self):
        a=np.tile(self.q,(8,1));a[:,2]+=4.
        sent,_=self.guard.propose(a,self.q,self.obs(1),1.)
        self.assertEqual(sent[2],4.)

    def test_recording_and_policy_share_identical_numeric_transport(self):
        buses={s:Double() for s in SIDES}
        goals={s:dict(zip(JOINTS,self.q[k*6:(k+1)*6])) for k,s in enumerate(SIDES)}
        goals['left']['elbow_flex']=4.
        write_bimanual_goals(buses,goals)
        buses['left'].sync_write.assert_called_once_with('Goal_Position',goals['left'],num_retry=0)
        goals['right']['elbow_flex']=float('nan')
        for b in buses.values():reset_calls(b)
        with self.assertRaises(ValueError):write_bimanual_goals(buses,goals)
        for b in buses.values():b.sync_write.assert_not_called()

    def test_bad_start_jump_domain_and_age_stop_without_clipping(self):
        a=np.tile(self.q,(8,1));a[:,0]=7
        with self.assertRaisesRegex(ValueError,'jump'):self.guard.propose(a,self.q,self.obs(1),1)
        a[:,0]=0;a[-1,0]=101
        with self.assertRaisesRegex(ValueError,'domain'):self.guard.propose(a,self.q,self.obs(1),1)
        a[-1,0]=0
        with self.assertRaises(ValueError):self.guard.propose(a,self.q,self.obs(1),2)
        q=self.q.copy();q[2]=20
        with self.assertRaisesRegex(ValueError,'start'):self.guard.propose(a,q,self.obs(1),1)

    def test_gripper_keeps_contact_gap_protection(self):
        a=np.tile(self.q,(8,1));a[:,5]=0
        sent,_=self.guard.propose(a,self.q,self.obs(1),1)
        self.assertGreaterEqual(sent[5],48.)

    def test_cache_verification_has_no_contact_or_tracking_side_effects(self):
        a=np.tile(self.q,(8,1));a[:,5]=0
        for clutch in self.guard.grippers:clutch.update=Double(wraps=clutch.update)
        self.guard.check_body_proposal(a,self.q)
        self.guard.check_body_proposal(a,self.q)
        for clutch in self.guard.grippers:clutch.update.assert_not_called()
        self.assertFalse(self.guard.committed)
        np.testing.assert_array_equal(self.guard.last,self.q)
        self.assertEqual(self.guard.stalls,{})
        self.guard.propose(a,self.q,self.obs(1),1)
        for clutch in self.guard.grippers:self.assertEqual(clutch.update.call_count,1)

    def test_fresh_unsafe_step_still_rejected_by_cache_precheck(self):
        a=np.tile(self.q,(8,1));a[:,3]=6.01
        with self.assertRaisesRegex(ValueError,'command jump'):
            self.guard.check_body_proposal(a,self.q)
        np.testing.assert_array_equal(self.guard.last,self.q)

    def test_no_total_one_point_five_envelope(self):
        q=self.q.copy()
        for t in range(5):
            a=np.tile(q,(8,1));a[:,2]+=2.
            sent,_=self.guard.propose(a,q,self.obs(t),t);self.guard.commit(sent);q=sent
        self.assertEqual(q[2],10.)

    def test_sustained_stall_stops_but_small_static_offset_does_not(self):
        a=np.tile(self.q,(8,1));a[:,2]=4
        sent,_=self.guard.propose(a,self.q,self.obs(0),0);self.guard.commit(sent)
        self.guard.propose(a,self.q,self.obs(.1),.1)
        with self.assertRaisesRegex(ValueError,'stall'):self.guard.propose(a,self.q,self.obs(2),2)
        q=self.q.copy();q[2]=2
        self.guard.propose(a,q,self.obs(3),3)


if __name__=='__main__':unittest.main()
