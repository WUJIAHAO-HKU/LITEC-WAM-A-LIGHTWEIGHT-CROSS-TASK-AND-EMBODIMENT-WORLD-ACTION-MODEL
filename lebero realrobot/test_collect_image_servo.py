import unittest
import cv2
import numpy as np
from collect_image_servo import PatchLocator, schedule


class CollectorTests(unittest.TestCase):
    def test_schedule_independent_bounded_and_disjoint(self):
        plan = schedule()
        self.assertEqual(len(plan), 12)
        self.assertTrue(all(sum(v != 0 for v in p) == 1 and max(map(abs, p)) <= 1.2 for _, p in plan))
        self.assertFalse({p for s,p in plan if s == "train"} & {p for s,p in plan if s == "validation"})

    def test_landmark_translation_and_loss(self):
        rng = np.random.default_rng(9)
        frame = rng.integers(0, 256, (240,320,3), dtype=np.uint8)
        tracker = PatchLocator(frame, (110,90,48,40))
        moved = cv2.warpAffine(frame, np.float32([[1,0,9],[0,1,-5]]), (320,240))
        uv, score = tracker.locate(moved)
        np.testing.assert_allclose(uv, [143,105], atol=.1)
        self.assertGreater(score, .99)
        with self.assertRaises(RuntimeError):
            tracker.locate(np.zeros_like(frame))

    def test_small_rotation_is_matched_without_relaxing_appearance_gate(self):
        rng = np.random.default_rng(11)
        frame = rng.integers(0, 256, (240,320,3), dtype=np.uint8)
        frame = cv2.GaussianBlur(frame, (3,3), 0)
        tracker = PatchLocator(frame, (110,90,48,40))
        matrix = cv2.getRotationMatrix2D((134,110), 3, 1.)
        matrix[:,2] += [4,-3]
        moved = cv2.warpAffine(frame, matrix, (320,240))
        uv, score = tracker.locate(moved)
        np.testing.assert_allclose(uv, [138,107], atol=.3)
        self.assertGreaterEqual(score, .8)


if __name__ == "__main__":
    unittest.main()
