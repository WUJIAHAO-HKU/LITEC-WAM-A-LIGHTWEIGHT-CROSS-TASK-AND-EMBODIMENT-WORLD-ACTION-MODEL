import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from bottle_geometry import detect_scene, read_bgr, compare_geometry
from bottle_task_control import GripperHolds, GraspEvidence, BottleTaskGate, grasp_verified, image_correction

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests/fixtures/bottle_geometry"
REFERENCE = FIXTURES / "reference.jpg"


class GeometryTests(unittest.TestCase):
    def test_reference_parts_have_correct_locations(self):
        scene = detect_scene(read_bgr(REFERENCE))
        self.assertTrue(scene.observed, scene.reasons)
        np.testing.assert_allclose(scene.cap.center, [249, 355], atol=5)
        self.assertGreater(scene.neck.center[0], scene.body.center[0] + 50)

    def test_three_real_label_rotations(self):
        for name in ("bottle_retry_1222.png", "bottle_ready_check.png", "bottle_ready_latest.png", "live_settled.png"):
            with self.subTest(name=name):
                scene = detect_scene(read_bgr(FIXTURES / name))
                self.assertTrue(scene.observed, scene.reasons)
                self.assertTrue(420 < scene.body.center[0] < 540)
                self.assertTrue(245 < scene.cap.center[0] < 305)

    def test_blank_and_missing_neck_rejected(self):
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.assertFalse(detect_scene(image).observed)
        cv2.rectangle(image, (430, 250), (500, 325), (190, 70, 100), -1)
        cv2.circle(image, (250, 355), 20, (190, 70, 100), -1)
        self.assertFalse(detect_scene(image).observed)

    def test_ambiguous_caps_rejected(self):
        image = read_bgr(REFERENCE)
        cv2.circle(image, (320, 410), 20, (190, 70, 100), -1)
        self.assertIn("cap_missing_or_ambiguous", detect_scene(image).reasons)

    def test_pixels_not_claimed_as_robot_calibration(self):
        scene = detect_scene(read_bgr(REFERENCE))
        result = compare_geometry(scene, scene)
        self.assertFalse(result["metric_pose_available"])
        self.assertNotIn("ready", result["status"])


class FeedbackTests(unittest.TestCase):
    def evidence(self):
        return GraspEvidence(.1, True, True, (10., -4.), (10., -4.), 1., True, 1, 10.)

    def sequence(self, item):
        return [replace(item,sequence=i+1,captured_at=10.+i*.1) for i in range(3)]

    def test_contact_or_jaw_closure_alone_not_success(self):
        good = self.evidence()
        self.assertTrue(grasp_verified(self.sequence(good)))
        self.assertFalse(grasp_verified([good] * 3))
        for field, value in (("lift_confirmed", False), ("contact", False), ("object_visible", False),
                             ("frame_age_s", 1.), ("object_displacement_px", (0., 0.)),
                             ("relative_drift_px", 9.), ("frame_age_s", float("nan"))):
            with self.subTest(field=field):
                self.assertFalse(grasp_verified(self.sequence(replace(good, **{field: value}))))
        self.assertFalse(grasp_verified([good]))

    def test_stage_order_and_visual_fit_are_required(self):
        gate = BottleTaskGate()
        data = self.sequence(self.evidence())
        self.assertFalse(gate.grasp("right", data))
        self.assertTrue(gate.grasp("left", data))
        self.assertTrue(gate.grasp("right", data))
        self.assertFalse(gate.fitted(both_holds_verified=True, wrist_fit_verified=False, frame_age_s=.1))
        self.assertTrue(gate.fitted(both_holds_verified=True, wrist_fit_verified=True, frame_age_s=.1))
        self.assertFalse(gate.placed(bottle_supported=True, cap_retained=True, hands_clear=True, frame_age_s=3))
        self.assertTrue(gate.placed(bottle_supported=True, cap_retained=True, hands_clear=True, frame_age_s=.1))
        self.assertEqual(gate.phase, "complete")

    def test_hold_preload_survives_other_arm_moves(self):
        holds = GripperHolds()
        self.assertEqual(holds.latch("left", 10, 42), 40.5)
        pose = {"left": {"gripper": 42., "shoulder_pan": 10.}, "right": {"gripper": 19.}}
        result = holds.apply(pose)
        self.assertEqual(result["left"]["gripper"], 40.5)
        self.assertEqual(pose["left"]["gripper"], 42.)
        self.assertEqual(holds.latch("left", 50, 49), 50)

    def test_image_servo_requires_calibration_and_bounds_step(self):
        with self.assertRaises(ValueError):
            image_correction([30, 20], np.eye(2), calibrated=False)
        with self.assertRaises(ValueError):
            image_correction([30, 20], [[1, 1], [0, 0]], calibrated=True)
        correction = image_correction([30, 20], np.eye(2), calibrated=True)
        self.assertLessEqual(np.max(np.abs(correction)), 1.)
        self.assertGreater(correction[0], 0.)


if __name__ == "__main__":
    unittest.main()
