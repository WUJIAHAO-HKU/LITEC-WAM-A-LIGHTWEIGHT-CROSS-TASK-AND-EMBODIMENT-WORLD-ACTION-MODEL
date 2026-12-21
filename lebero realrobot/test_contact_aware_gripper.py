import unittest

from contact_aware_gripper import ContactAwareGripper


class ContactAwareGripperTest(unittest.TestCase):
    def test_free_motion_does_not_latch(self):
        guard = ContactAwareGripper()
        for value in (50.0, 52.0, 54.0, 56.0, 58.0):
            decision = guard.update(leader=value, desired=value, follower=value - 0.2)
            self.assertFalse(guard.latched)
            self.assertIsNone(decision.event)

    def test_contact_latches_and_discards_further_closing(self):
        guard = ContactAwareGripper(confirmation_cycles=3)
        guard.update(leader=50.0, desired=50.0, follower=50.0)
        for leader, desired in ((54.0, 54.0), (57.0, 57.0), (60.0, 60.0), (63.0, 63.0)):
            decision = guard.update(leader=leader, desired=desired, follower=51.0)
        self.assertTrue(guard.latched)
        self.assertEqual(decision.event, "contact")
        hold = decision.target
        later = guard.update(leader=70.0, desired=70.0, follower=51.0)
        self.assertEqual(later.target, hold)

    def test_reverse_motion_releases_and_rebases(self):
        guard = ContactAwareGripper(confirmation_cycles=2, release_travel=2.0)
        guard.update(leader=40.0, desired=40.0, follower=40.0)
        guard.update(leader=45.0, desired=45.0, follower=41.0)
        guard.update(leader=47.0, desired=47.0, follower=41.0)
        contact = guard.update(leader=49.0, desired=49.0, follower=41.0)
        self.assertTrue(contact.engage_haptic)
        released = guard.update(leader=46.9, desired=46.9, follower=41.0)
        self.assertTrue(released.release_haptic)
        self.assertFalse(released.rebase)
        self.assertFalse(guard.latched)

    def test_removed_object_auto_releases_and_restores_nominal_mapping(self):
        guard = ContactAwareGripper(
            confirmation_cycles=2,
            preload=1.0,
            contact_loss_travel=0.35,
            contact_loss_cycles=2,
            recovery_step=1.0,
        )
        guard.update(leader=40.0, desired=40.0, follower=40.0)
        guard.update(leader=46.0, desired=46.0, follower=41.0)
        guard.update(leader=48.0, desired=48.0, follower=41.0)
        contact = guard.update(leader=50.0, desired=50.0, follower=41.0)
        self.assertEqual(contact.event, "contact")
        guard.update(leader=55.0, desired=55.0, follower=41.4)
        released = guard.update(leader=55.0, desired=55.0, follower=41.8)
        self.assertEqual(released.event, "contact_lost")
        self.assertEqual(released.target, 41.8)
        # Recovery is continuous but cannot leave a permanent contact offset.
        targets = []
        feedback = released.target
        for _ in range(20):
            decision = guard.update(leader=55.0, desired=55.0, follower=feedback)
            targets.append(decision.target)
            feedback = decision.target
        self.assertAlmostEqual(targets[-1], 55.0)

    def test_opening_direction_contact_is_symmetric(self):
        guard = ContactAwareGripper(confirmation_cycles=2)
        guard.update(leader=60.0, desired=60.0, follower=60.0)
        guard.update(leader=55.0, desired=55.0, follower=59.0)
        guard.update(leader=52.0, desired=52.0, follower=59.0)
        decision = guard.update(leader=50.0, desired=50.0, follower=59.0)
        self.assertTrue(guard.latched)
        self.assertLess(decision.target, 59.0)


if __name__ == "__main__":
    unittest.main()
