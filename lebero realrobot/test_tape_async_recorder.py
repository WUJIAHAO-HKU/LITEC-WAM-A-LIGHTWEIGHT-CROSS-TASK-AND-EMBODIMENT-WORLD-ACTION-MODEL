import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from tape_async_recorder import DualRecorder


class RecorderTests(unittest.TestCase):
    def test_image_only_mode_preserves_every_pair_without_video(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = {'global':np.full((480,640,3),70,np.uint8),'wrist':np.full((480,640,3),190,np.uint8)}
            recorder = DualRecorder(directory,write_video=False)
            for i in range(3): recorder.submit(i, frames)
            self.assertEqual(recorder.close(),{'submitted':3,'saved_pairs':3,'dropped_frames':0})
            self.assertEqual(list(Path(directory).glob('*.avi')),[])
            for role,frame in frames.items():
                for i in range(3):
                    path=Path(directory)/role/f'{i:06d}.png'
                    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR),frame)

    def test_all_frames_saved_losslessly_and_videos_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = {'global':np.full((480,640,3),100,np.uint8),'wrist':np.full((480,640,3),180,np.uint8)}
            recorder = DualRecorder(directory)
            for i in range(3): recorder.submit(i, frames)
            result = recorder.close()
            self.assertEqual(result['saved_pairs'],3)
            for role in frames:
                for i in range(3):
                    path = Path(directory)/role/f'{i:06d}.png'
                    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR),frames[role])
                cap = cv2.VideoCapture(str(Path(directory)/(role+'.avi')))
                try: self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),3)
                finally: cap.release()

    def test_failed_writer_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = DualRecorder(directory)
            recorder.error = 'Injected write failure'
            with self.assertRaises(RuntimeError): recorder.check()
            with self.assertRaises(RuntimeError): recorder.close()


if __name__ == '__main__': unittest.main()
