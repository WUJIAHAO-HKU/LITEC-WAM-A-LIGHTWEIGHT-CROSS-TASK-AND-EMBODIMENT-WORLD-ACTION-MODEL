"""Read-only observer of inference PNGs. Never opens cameras or motor ports."""
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np

from bimanual_recording import CameraFrame


class InferenceObservationController:
    observation_only = True
    busy = False

    def __init__(self, root, run=None):
        self.data_root = Path(root)
        self.explicit_run = Path(run) if run else None
        self.run_folder = None
        self.hardware = SimpleNamespace(connected=False)
        self.cameras = SimpleNamespace(mapping={'front': '推理文件流'})
        self.latest_frames = {}
        self.camera_errors = {}
        self.recordings = []
        self.selected_folder = None
        self.state = '等待推理画面'
        self.status = '只读观测：不占相机、不连接串口；关闭窗口不会停止推理。'
        self.error = ''
        self.frame_status = '等待全局相机图像'
        self._next_poll = 0.
        self._key = None
        self._sample = None

    def _find_run(self):
        if self.explicit_run is not None:
            return self.explicit_run
        # Launcher names contain sortable timestamps; do not select home runs.
        runs = [p for p in self.data_root.glob('user_inference_*') if p.is_dir()]
        return max(runs, key=lambda p: p.name) if runs else None

    def tick(self):
        now = time.monotonic()
        if now < self._next_poll:
            return
        self._next_poll = now + .2
        try:
            self._poll(now)
            self.error = ''
        except (OSError, ValueError, cv2.error) as exc:
            self.latest_frames = {}
            self.error = '观测文件暂不可读：' + str(exc)
            self.state = '等待可读画面'

    def _poll(self, now):
        run = self._find_run()
        if run != self.run_folder:
            self.run_folder = run
            self._key = self._sample = None
            self.latest_frames = {}
        if run is None:
            return
        self.status = '只读观测：' + run.name
        self.data_root_display = run
        stopped = (run / 'summary.json').exists()
        paths = sorted((run / 'global').glob('*.png'), reverse=True)
        self.latest_frames = {}
        self.state = '推理已结束' if stopped else '等待新画面'
        self.frame_status = '推理已结束；无可显示画面' if stopped else '等待全局画面写入'
        # PNG writer can be in progress. Retry later, or show the previous
        # decodable fresh frame; never treat decoding failure as robot failure.
        for path in paths[:3]:
            stat = path.stat()
            age = time.time() - stat.st_mtime
            if age < -.1 or age > 1.:
                self.frame_status = '画面未更新（非实时）；检查推理终端'
                self.state = '推理已结束' if stopped else '画面未更新'
                break
            key = (path, stat.st_mtime_ns, stat.st_size)
            if key != self._key:
                data = path.read_bytes()
                if not data or not data.endswith(b'IEND\xaeB`\x82'):
                    continue
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                # This is file-save time, NOT a camera exposure timestamp.
                self._sample = CameraFrame(frame, now - max(0., age), int(path.stem))
                self._key = key
            self.latest_frames = {'front': self._sample}
            self.state = '推理已结束' if stopped else '接收推理画面'
            self.frame_status = (('已结束 / 最后保存帧' if stopped else '推理保存画面')
                                 + f' #{path.stem} / 写入距今 {max(0., age):.2f}s')
            break
        self.camera_errors = {'front': self.frame_status}

    # Intentionally no hardware object/method that can issue a command.
    def _disabled(self, *args, **kwargs):
        self.status = '观测模式不控制机械臂；停止推理请在推理终端按 Ctrl+C。'

    connect = return_home = start_recording = finish_recording = _disabled
    start_replay = set_current_as_initial = swap_wrists = release_torque = _disabled
    select_recording = _disabled

    def close(self):
        pass
