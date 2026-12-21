"""Regression for the 18:12 trial: raw closing targets straddle a clutch goal."""
import unittest
from test_doubles import Double
import numpy as np
from tape_action_chunk import ActionPrefix,review_cached_prefix


def obs(t):
    return [dict(host_sample_monotonic=t,camera={r:dict(received_monotonic=t) for r in ('global','wrist')})]


class GripperReviewTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((8,12));self.a[:,5]=1.5344734;self.a[:,11]=1.
        self.fresh=self.a.copy();self.fresh[:,5]=.1269264
        self.previous=self.a[0].copy();self.previous[5]=.5661157
        self.q=self.previous.copy();self.q[5]=2.0661157
        self.p=ActionPrefix(2);self.p.load(self.a,obs(10.),10.02);self.p.commit()
        self.limits=np.full(12,4.)

    def review(self):
        return self.p.review(self.fresh,10.094,self.previous,self.limits,measured=self.q)

    def test_logged_same_closing_direction_not_false_reversal(self):
        old=self.p.review(self.fresh,10.094,self.previous,self.limits)
        self.assertTrue(old['replace_prefix'])
        result=self.review()
        self.assertFalse(result['replace_prefix'])
        self.assertEqual(result['previous_goal_reversal_joint_indices'],[5])
        self.assertEqual(result['reversal_joint_indices'],[])

    def test_real_open_close_conflict_still_vetoed(self):
        self.q[5]=1.
        result=self.review()
        self.assertTrue(result['replace_prefix'])
        self.assertIn(5,result['reversal_joint_indices'])

    def test_large_same_direction_difference_still_vetoed(self):
        self.a[:,5]=5.;self.p.actions=self.a.copy();self.q[5]=10.
        result=self.review()
        self.assertTrue(result['replace_prefix'])
        self.assertIn('cached_target_differs_from_fresh_prediction',result['reasons'])

    def test_body_reversal_reference_unchanged(self):
        self.p.actions[:,3]=1.53;self.previous[3]=.566;self.fresh[:,3]=.126;self.q[3]=2.066
        result=self.review()
        self.assertTrue(result['replace_prefix'])
        self.assertIn(3,result['reversal_joint_indices'])

    def test_invalid_measurement_never_allows_cache(self):
        for value in (float('nan'),-1.,101.):
            self.q[5]=value
            with self.assertRaises(ValueError):self.review()

    def test_integrated_review_refreshes_grippers_without_mutating_body_or_plan(self):
        guard=Double(last=self.previous.copy(),step=self.limits.copy())
        selected,reuse,result=review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)
        self.assertTrue(reuse)
        expected=self.a.copy();expected[:,[5,11]]=self.fresh[:,[5,11]]
        np.testing.assert_array_equal(selected,expected)
        np.testing.assert_array_equal(self.p.actions,self.a)
        np.testing.assert_array_equal(guard.last,self.previous)
        self.assertEqual(guard.check_body_proposal.call_count,2)
        self.assertFalse(result['command_blended'])
        self.assertFalse(result['command_clipped'])

    def test_1853_gripper_conflict_does_not_reset_body(self):
        self.q[5]=2.066
        self.p.actions[:,5]=2.772
        self.fresh[:,5]=1.451
        self.p.actions[:,1]=1.
        self.fresh[:,1]=.7
        guard=Double(last=self.previous.copy(),step=self.limits.copy())
        selected,reuse,result=review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)
        self.assertTrue(reuse)
        self.assertEqual(self.p.index,1)
        self.assertIn(5,result['reversal_joint_indices'])
        self.assertNotIn(5,result['veto_reversal_joint_indices'])
        np.testing.assert_array_equal(selected[:,5],self.fresh[:,5])
        np.testing.assert_array_equal(selected[:,1],np.ones(8))

    def test_latest_gripper_opening_not_replaced_with_cached_closing(self):
        self.p.actions[:,5]=0.
        self.fresh[:,5]=50.
        guard=Double(last=self.previous.copy(),step=self.limits.copy())
        selected,reuse,_=review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)
        self.assertTrue(reuse)
        self.assertEqual(selected[0,5],50.)

    def test_body_conflict_still_replans_entire_chunk(self):
        self.p.actions[:,0]=1.
        self.fresh[:,0]=-1.
        guard=Double(last=self.previous.copy(),step=self.limits.copy())
        selected,reuse,_=review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)
        self.assertFalse(reuse)
        self.assertIs(selected,self.fresh)

    def test_invalid_fresh_finger_never_hides_behind_valid_cache(self):
        self.fresh[:,5]=-1.
        guard=Double(last=self.previous.copy(),step=self.limits.copy())
        with self.assertRaises(ValueError):
            review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)

    def test_refresh_still_runs_identical_contact_clutch(self):
        import copy
        from tape_direct_control import DirectModelGoalGuard
        profile=dict(schema='teleop_direct_admission_v1',initial_reference=self.q.tolist(),
                     goal_gap_limit=[10.]*12,goal_step_limit=[4.]*12,initial_tolerance=2.)
        config=dict(gap_threshold=1.2,motion_epsilon=.2,confirmation_cycles=2,
                    preload=1.5,max_command_gap=2.)
        guard=DirectModelGoalGuard(self.q,config,profile)
        guard.last=self.previous.copy();guard.committed=True
        reference=copy.deepcopy(guard)
        for _ in range(4):
            selected,reuse,_=review_cached_prefix(self.p,self.fresh,10.094,self.q,guard,obs(10.094),lambda:10.15)
            self.assertTrue(reuse)
            sent,contact=guard.propose(selected,self.q,obs(10.094),10.15)
            expected,expected_contact=reference.propose(self.fresh,self.q,obs(10.094),10.15)
            np.testing.assert_array_equal(sent[[5,11]],expected[[5,11]])
            self.assertEqual(contact,expected_contact)
            guard.commit(sent);reference.commit(expected)


if __name__=='__main__':unittest.main()
