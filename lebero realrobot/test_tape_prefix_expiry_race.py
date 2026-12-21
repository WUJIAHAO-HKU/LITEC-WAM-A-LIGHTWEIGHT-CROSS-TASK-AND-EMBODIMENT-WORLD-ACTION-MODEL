"""Clock-controlled regression tests; no cameras, serial ports or motors."""
import unittest
from test_doubles import Double
import numpy as np
from tape_action_chunk import ActionPrefix, PrefixExpired, review_cached_prefix


def obs(t):
    return [dict(host_sample_monotonic=t,camera={r:dict(received_monotonic=t,sequence=1)
                                               for r in ('global','wrist')})]


class PrefixExpiryRaceTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((8,12));self.a[:,[5,11]]=50
        self.source=obs(10.031)
        self.source[0]['camera']['global']['received_monotonic']=10.
        self.prefix=ActionPrefix(2)
        self.prefix.load(self.a,self.source,10.08,anchor=10.031)
        self.prefix.commit()
        self.guard=Double(last=self.a[0].copy(),step=np.full(12,4.))

    def test_exact_250ms_old_plan_after_passing_240ms_check(self):
        self.assertIsNone(self.prefix.discard_if_expired(obs(10.2),10.24))
        fresh=self.a.copy()
        clock=Double(side_effect=[10.24,10.25])
        selected,reuse,review=review_cached_prefix(self.prefix,fresh,10.2,self.a[0],
                                                  self.guard,obs(10.2),clock)
        self.assertFalse(reuse)
        self.assertFalse(self.prefix.active)
        self.assertIs(selected,fresh)
        self.assertIn('expired_during_review',review['reasons'][0])
        # Original timestamps, not selection-time relabeling.
        self.prefix.load(selected,obs(10.2),10.25,anchor=10.2)
        self.assertEqual(self.prefix.source[-1]['host_sample_monotonic'],10.2)
        self.assertEqual(self.prefix.index,0)

    def test_contradicted_plan_not_read_again_before_discard(self):
        fresh=self.a.copy();fresh[:,0]=3
        self.prefix.selected_chunk=Double(side_effect=AssertionError('Must not select rejected cache'))
        selected,reuse,_=review_cached_prefix(self.prefix,fresh,10.2,self.a[0],
                                              self.guard,obs(10.2),lambda:10.25)
        self.assertFalse(reuse)
        self.assertIs(selected,fresh)
        self.prefix.selected_chunk.assert_not_called()

    def test_fresh_sensor_expiry_is_not_recovered(self):
        with self.assertRaises(ValueError) as error:
            review_cached_prefix(self.prefix,self.a,10.2,self.a[0],self.guard,obs(10),lambda:10.25)
        self.assertNotIsInstance(error.exception,PrefixExpired)
        self.assertTrue(self.prefix.active)

    def test_invalid_fresh_action_is_never_hidden_by_cache(self):
        self.guard.check_body_proposal.side_effect=ValueError('proposed command jump')
        with self.assertRaisesRegex(ValueError,'command jump'):
            review_cached_prefix(self.prefix,self.a,10.2,self.a[0],self.guard,obs(10.2),lambda:10.24)

    def test_expiry_before_any_motor_write_cancels_both(self):
        reason=self.prefix.admit_delivery(obs(10.2),10.25,writes_started=False)
        self.assertIsNotNone(reason)
        self.assertFalse(self.prefix.active)

    def test_expiry_after_first_arm_write_must_stop(self):
        with self.assertRaises(PrefixExpired):
            self.prefix.admit_delivery(obs(10.2),10.25,writes_started=True)
        self.assertTrue(self.prefix.active)

    def test_stale_live_input_before_first_write_must_stop(self):
        with self.assertRaises(ValueError) as error:
            self.prefix.admit_delivery(obs(10),10.25,writes_started=False)
        self.assertNotIsInstance(error.exception,PrefixExpired)
        self.assertTrue(self.prefix.active)

    def test_agreed_and_valid_prefix_preserved(self):
        selected,reuse,review=review_cached_prefix(self.prefix,self.a,10.2,self.a[0],
                                                  self.guard,obs(10.2),lambda:10.24)
        self.assertTrue(reuse)
        self.assertFalse(review['replace_prefix'])
        np.testing.assert_array_equal(selected,self.a)
        self.assertEqual(self.prefix.index,1)


if __name__=='__main__':unittest.main()
