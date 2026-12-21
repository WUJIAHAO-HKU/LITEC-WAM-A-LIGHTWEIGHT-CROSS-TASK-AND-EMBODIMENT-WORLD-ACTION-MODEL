import unittest
import numpy as np
from tape_action_chunk import ActionPrefix, PrefixExpired

def obs(t):
    return [{'host_sample_monotonic':t,'camera':{
        r:{'received_monotonic':t,'sequence':1} for r in ('global','wrist')}}]

class PrefixTests(unittest.TestCase):
    def plan(self,k=4):
        p=ActionPrefix(k)
        a=np.repeat(np.arange(8,dtype=float)[:,None],12,axis=1)
        p.load(a,obs(10),10.03)
        return p,a

    def test_order_not_jump_and_exhaustion(self):
        p,a=self.plan()
        for i in range(4):
            now=10.03+i*.094
            np.testing.assert_array_equal(p.selected_chunk(obs(now),now)[0],a[i])
            p.commit()
        self.assertFalse(p.active)

    def test_new_frames_do_not_refresh_plan(self):
        p,_=self.plan()
        p.commit()
        with self.assertRaises(ValueError):p.selected_chunk(obs(11),11)

    def test_stale_live_frames_stop(self):
        p,_=self.plan()
        p.commit();p.commit();p.commit()
        with self.assertRaises(ValueError):p.selected_chunk(obs(10),10.312)

    def test_no_early_burst(self):
        p,_=self.plan()
        p.commit()
        with self.assertRaises(ValueError):p.selected_chunk(obs(10.04),10.04)

    def test_domain_and_steps(self):
        with self.assertRaises(ValueError):ActionPrefix(3)
        p,a=self.plan();p.clear();a[7,0]=101
        with self.assertRaises(ValueError):p.load(a,obs(10),10)

    def test_clear_discards_prearm_plan(self):
        p,_=self.plan();p.clear()
        self.assertFalse(p.active)
        with self.assertRaises(ValueError):p.commit()

    def test_default_first_only(self):
        p,_=self.plan(1);p.commit()
        self.assertFalse(p.active)

    def test_actual_reported_expiry_replans_without_old_goal(self):
        p,a=self.plan(2)
        # Recorded failure: state/global age .218, wrist age .265 > .244.
        source=obs(10.047)
        source[0]['camera']['wrist']['received_monotonic']=10.
        p.clear();p.load(a,source,10.094);p.commit()
        reason=p.discard_if_expired(obs(10.25),10.265)
        self.assertIsNotNone(reason)
        self.assertFalse(p.active)
        with self.assertRaises(ValueError):p.selected_chunk(obs(10.265),10.265)
        p.load(a+1,obs(10.265),10.28)
        np.testing.assert_array_equal(p.selected_chunk(obs(10.28),10.28)[0],a[0]+1)

    def test_live_stale_not_silently_recovered(self):
        p,_=self.plan(2);p.commit()
        with self.assertRaises(ValueError) as error:
            p.discard_if_expired(obs(10),10.3)
        self.assertNotIsInstance(error.exception,PrefixExpired)

    def test_early_slot_not_recovered(self):
        p,_=self.plan(2);p.commit()
        with self.assertRaises(ValueError):p.discard_if_expired(obs(10.04),10.04)

    def test_expired_after_selection_before_write(self):
        p,_=self.plan(2);p.commit()
        p.selected_chunk(obs(10.124),10.124)
        self.assertIsNotNone(p.discard_if_expired(obs(10.25),10.25))
        self.assertFalse(p.active)

    def test_review_compares_same_time_not_same_array_slot(self):
        p,a=self.plan(2);p.commit()
        fresh=a+1.5
        result=p.review(fresh,10+.094*1.5,np.zeros(12),np.full(12,4.))
        self.assertFalse(result['replace_prefix'])
        np.testing.assert_allclose(result['same_time_old_target'],fresh[0])
        self.assertAlmostEqual(result['aligned_old_slot'],1.5)

    def test_opposed_second_step_is_discarded_not_blended(self):
        p,a=self.plan(2);p.commit()
        p.actions[:,3]=[45.66,48.14,50.,51.,52.,53.,54.,55.]
        fresh=a.copy();fresh[:,3]=43.08
        previous=np.zeros(12);previous[3]=45.66
        result=p.review(fresh,10.141,previous,np.full(12,4.895))
        self.assertTrue(result['replace_prefix'])
        self.assertIn(3,result['reversal_joint_indices'])
        self.assertFalse(result['command_blended'])
        np.testing.assert_array_equal(fresh[:,3],np.full(8,43.08))
        self.assertEqual(p.index,1) # Review is read-only, caller must choose.

    def test_review_does_not_ignore_gripper_opening(self):
        p,a=self.plan(2);p.commit()
        p.actions[:,5]=10.
        fresh=a.copy();fresh[:,5]=30.
        previous=np.zeros(12);previous[5]=20.
        result=p.review(fresh,10.1,previous,np.full(12,10.))
        self.assertTrue(result['replace_prefix'])
        self.assertIn(5,result['reversal_joint_indices'])

    def test_review_outside_overlap_does_not_extrapolate(self):
        p,a=self.plan(2);p.commit()
        result=p.review(a,10.8,np.zeros(12),np.full(12,4.))
        self.assertTrue(result['replace_prefix'])
        self.assertIsNone(result['same_time_old_target'])

    def test_bad_fresh_prediction_is_not_replaced_by_cache(self):
        p,a=self.plan(2);p.commit();a[0,0]=101
        with self.assertRaises(ValueError):p.review(a,10.1,np.zeros(12),np.full(12,4.))

    def test_review_rejects_repeated_or_invalid_anchor(self):
        for stamp in (10.,9.,float('nan')):
            p,a=self.plan(2);p.commit()
            with self.assertRaises(ValueError):p.review(a,stamp,np.zeros(12),np.full(12,4.))

    def test_load_preserves_model_anchor_not_completion_time(self):
        p,a=self.plan(2);p.clear();p.load(a,obs(10.02),10.07,anchor=10.02)
        self.assertEqual(p.anchor,10.02)
        self.assertEqual(p.first_at,10.07)
        p.clear()
        with self.assertRaises(ValueError):p.load(a,obs(10),10.02,anchor=11.)

if __name__=='__main__':unittest.main()
