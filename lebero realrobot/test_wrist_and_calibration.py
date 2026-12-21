import copy
from dataclasses import replace
import unittest

import cv2
import numpy as np

from wrist_feedback import WristTracker
from image_servo_calibration import fit_calibration


class WristTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.image = rng.integers(0,256,(240,320,3),dtype=np.uint8)
        self.image = cv2.GaussianBlur(self.image,(3,3),0)
        self.roi = (140,140,90,70)

    def test_static_scene_does_not_establish_hold(self):
        tracker = WristTracker(self.image,self.roi,1,1.)
        for i in range(2,6):
            result = tracker.update(self.image,i,1.+i*.1,1.+i*.1)
            self.assertFalse(result.holding_candidate)

    def test_camera_motion_with_fixed_object_patch_is_only_candidate(self):
        tracker = WristTracker(self.image,self.roi,1,1.)
        for i in range(1,5):
            image = cv2.warpAffine(self.image,np.float32([[1,0,3*i],[0,1,0]]),(320,240))
            image[135:215,135:235] = self.image[135:215,135:235]
            result = tracker.update(image,i+1,1.+i*.1,1.+i*.1)
        self.assertTrue(result.holding_candidate)
        self.assertFalse(result.lift_confirmed)
        self.assertFalse(result.fit_confirmed)

    def test_slipping_object_is_not_hold_candidate(self):
        tracker = WristTracker(self.image,self.roi,1,1.)
        for i in range(1,5):
            image = cv2.warpAffine(self.image,np.float32([[1,0,3*i],[0,1,0]]),(320,240))
            result = tracker.update(image,i+1,1.+i*.1,1.+i*.1)
        self.assertFalse(result.holding_candidate)

    def test_duplicate_and_stale_frames(self):
        tracker = WristTracker(self.image,self.roi,1,1.)
        self.assertEqual(tracker.update(self.image,1,1.,1.1).reason,"duplicate_or_reordered_frame")
        self.assertEqual(tracker.update(self.image,2,1.1,2.).reason,"stale_frame")
        self.assertFalse(tracker.update(self.image,3,2.1,2.1).visible)

    def test_occluded_patch_invalidates_tracker(self):
        tracker = WristTracker(self.image,self.roi,1,1.)
        image = self.image.copy()
        image[120:230,120:250] = 0
        self.assertFalse(tracker.update(image,2,1.1,1.1).visible)


def calibration_fixture():
    data = {"camera_id":"test","camera_session":"test-session","side":"left",
            "joint_names":["shoulder_pan","shoulder_lift"],"joint_units":"lerobot_normalized",
            "image_size":[640,480],"center_q":[0.,0.],"radius":2.,"provenance":"calibration_fixture"}
    data["fixed_q"] = {"elbow_flex":0.,"wrist_flex":0.,"wrist_roll":0.}
    matrix=np.array([[3.,1.],[-1.,4.]])
    points=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1),(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)]
    for split,indices in (("train",range(8)),("validation",range(8,12))):
        data[split]=[{"q_actual":points[i],"uv":(matrix@points[i]+[300,240]).tolist(),
                      "sequence":i+1,"camera_time":i*.1,"joint_time":i*.1,
                      "settled":True,"perturbation_id":str(i),"fixed_q_actual":dict(data["fixed_q"])} for i in indices]
    return data


class CalibrationTests(unittest.TestCase):
    def test_recovers_mapping_but_fixture_never_verified(self):
        result=fit_calibration(calibration_fixture())
        np.testing.assert_allclose(result.jacobian,[[3,1],[-1,4]],atol=1e-10)
        self.assertFalse(result.verified)
        self.assertIn("not_hardware_measured",result.reasons)

    def test_bad_validation_rejected(self):
        data=calibration_fixture()
        data["validation"][0]["uv"][0]+=12
        self.assertIn("held_out_prediction_error",fit_calibration(data).reasons)

    def test_correlated_joints_rejected(self):
        data=calibration_fixture()
        for row in data["train"]:
            row["q_actual"]=[row["q_actual"][0]]*2
        with self.assertRaises(ValueError): fit_calibration(data)

    def test_overlap_frames_and_unsynchronized_samples_rejected(self):
        for kind in ("sequence","perturbation_id","joint_time"):
            data=calibration_fixture()
            data["validation"][0][kind]= data["train"][0][kind] if kind != "joint_time" else 50
            with self.subTest(kind=kind),self.assertRaises(ValueError): fit_calibration(data)

    def test_runtime_context_and_trust_region(self):
        # Test-only object; never serialize a stub hardware approval.
        result=replace(fit_calibration(calibration_fixture()),verified=True,reasons=())
        args=dict(error_px=[2,1],q=[0,0],fixed_q=calibration_fixture()["fixed_q"],camera_id="test",camera_session="test-session",side="left",image_size=[640,480],frame_age_s=.1)
        self.assertLessEqual(np.max(np.abs(result.correction(**args))),.75)
        for key,value in (("q",[3,0]),("camera_id","changed"),("camera_session","reconnected"),
                          ("side","right"),("frame_age_s",2.),("error_px",[35,0]),
                          ("fixed_q",{**args["fixed_q"],"wrist_flex":1.})):
            with self.subTest(key=key),self.assertRaises(ValueError): result.correction(**{**args,key:value})


if __name__ == "__main__": unittest.main()
