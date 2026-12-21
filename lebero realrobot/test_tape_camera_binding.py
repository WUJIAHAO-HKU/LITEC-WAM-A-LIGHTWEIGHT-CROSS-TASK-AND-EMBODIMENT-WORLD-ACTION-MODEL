import unittest
from tape_camera_binding import resolve_binding, check_camera_warmup
from types import SimpleNamespace
from bimanual_recording import CameraWorker
import cv2


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.binding={'schema':'tape_verified_cameras_v1','backend':'DSHOW','views':{
            'global':{'device_path':'global-id','physical_role':'global','visual_evidence':'g.png'},
            'wrist':{'device_path':'right-id','physical_role':'right_wrist','visual_evidence':'w.png'}}}
        self.devices=[{'index':0,'device_path':'right-id','name':'same'},
                      {'index':2,'device_path':'left-id','name':'same'},
                      {'index':3,'device_path':'global-id','name':'same'}]

    def test_same_name_does_not_override_identity(self):
        self.assertEqual(resolve_binding(self.binding,self.devices)['wrist']['index'],0)

    def test_reorder_follows_device_not_index(self):
        self.devices[0]['index']=4
        self.assertEqual(resolve_binding(self.binding,self.devices)['wrist']['index'],4)

    def test_missing_camera_fails_not_fallback(self):
        with self.assertRaises(RuntimeError):resolve_binding(self.binding,self.devices[1:])

    def test_duplicate_identity_rejected(self):
        with self.assertRaises(RuntimeError):resolve_binding(self.binding,self.devices+[self.devices[0]])

    def test_missing_visual_review_rejected(self):
        self.binding['views']['wrist']['visual_evidence']=''
        with self.assertRaises(ValueError):resolve_binding(self.binding,self.devices)

    def test_strict_model_camera_has_no_backend_fallback(self):
        c=CameraWorker(0,640,480,15,backend=cv2.CAP_DSHOW,reconnect=False)
        self.assertEqual(c.backend,cv2.CAP_DSHOW)
        self.assertFalse(c.reconnect)
        self.assertTrue(CameraWorker(0,640,480,15).reconnect)

    def test_warmup_rejects_early_and_stale_frames(self):
        frame=SimpleNamespace(sequence=29,captured_monotonic=10.)
        cameras={'wrist':SimpleNamespace(snapshot=lambda:frame)}
        with self.assertRaises(RuntimeError):check_camera_warmup(cameras,10.05)
        frame.sequence=30
        check_camera_warmup(cameras,10.05)
        with self.assertRaises(RuntimeError):check_camera_warmup(cameras,10.2)


if __name__=='__main__':unittest.main()
