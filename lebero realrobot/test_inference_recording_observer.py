import os
os.environ.setdefault('SDL_VIDEODRIVER', 'offscreen')
os.environ.setdefault('SDL_AUDIODRIVER', 'offscreen')
import tempfile
import time
import unittest
from pathlib import Path
from test_doubles import patch

import cv2
import numpy as np

from inference_recording_observer import InferenceObservationController


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / 'user_inference_20260921_120000_k2'
        (self.run / 'global').mkdir(parents=True)
        self.controller = InferenceObservationController(self.root)

    def frame(self, index=0, run=None):
        path = (run or self.run) / 'global' / f'{index:06d}.png'
        ok, encoded = cv2.imencode('.png', np.full((48, 64, 3), 123, np.uint8))
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        return path

    def tick(self):
        self.controller._next_poll = 0
        self.controller.tick()

    def test_fresh_global_without_camera_access(self):
        self.frame()
        with patch('cv2.VideoCapture', side_effect=AssertionError('must not open camera')):
            self.tick()
        self.assertEqual(set(self.controller.latest_frames), {'front'})
        self.assertFalse(self.controller.hardware.connected)

    def test_old_frames_hidden(self):
        path = self.frame()
        self.tick()
        os.utime(path, (time.time() - 5, time.time() - 5))
        self.tick()
        self.assertFalse(self.controller.latest_frames)
        self.assertEqual(self.controller.state, '画面未更新')

    def test_partial_png_falls_back_then_recovers(self):
        self.frame()
        partial = self.run / 'global' / '000001.png'
        partial.write_bytes(b'partial')
        self.tick()
        self.assertEqual(self.controller.latest_frames['front'].sequence, 0)
        self.frame(1)
        self.tick()
        self.assertEqual(self.controller.latest_frames['front'].sequence, 1)

    def test_finished_never_labeled_live(self):
        self.frame()
        (self.run / 'summary.json').write_text('{}')
        self.tick()
        self.assertEqual(self.controller.state, '推理已结束')
        self.assertIn('已结束', self.controller.frame_status)

    def test_new_run_clears_previous_image(self):
        self.frame()
        self.tick()
        newer = self.root / 'user_inference_20260921_130000_k2'
        newer.mkdir()
        self.tick()
        self.assertEqual(self.controller.run_folder, newer)
        self.assertFalse(self.controller.latest_frames)

    def test_missing_run_and_partial_only(self):
        self.tick()
        self.assertFalse(self.controller.latest_frames)
        self.controller.explicit_run = self.root / 'not-yet-created'
        self.tick()
        self.assertFalse(self.controller.latest_frames)

    def test_actions_and_close_have_no_hardware_effects(self):
        for action in ('connect', 'return_home', 'start_recording', 'start_replay',
                       'swap_wrists', 'release_torque', 'set_current_as_initial', 'close'):
            getattr(self.controller, action)()
        self.assertFalse(self.controller.hardware.connected)
        self.assertFalse((self.run / 'STOP').exists())

    def test_same_pygame_ui_no_hardware_creation(self):
        import pygame
        import pygame_bimanual_recorder as ui
        self.frame()
        with patch.object(ui, 'BimanualHardware', side_effect=AssertionError('hardware')), \
             patch.object(ui, 'CameraHub', side_effect=AssertionError('camera')):
            app = ui.App(self.controller)
            try:
                self.tick()
                app._draw()
                self.assertTrue(all(not b.enabled() for b in app.buttons))
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h, unicode='h'))
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                app.run()
            finally:
                pygame.quit()


if __name__ == '__main__':
    unittest.main()
