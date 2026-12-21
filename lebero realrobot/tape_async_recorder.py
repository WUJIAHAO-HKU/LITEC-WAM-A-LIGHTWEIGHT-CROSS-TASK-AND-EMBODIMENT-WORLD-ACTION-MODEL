"""Bounded dual-view image/video writer; recording failures remain explicit."""
import queue
import threading
from pathlib import Path
import cv2


class DualRecorder:
    def __init__(self, directory, *, write_video=True):
        self.root = Path(directory)
        self.queue = queue.Queue(maxsize=32)
        self.error = None
        self.saved = 0
        self.submitted = 0
        self.writers = {}
        try:
            for role in ('global','wrist'):
                (self.root/role).mkdir()
                if not write_video:
                    continue
                writer = cv2.VideoWriter(str(self.root/(role+'.avi')),
                                        cv2.VideoWriter_fourcc(*'MJPG'), 1/.094, (640,480))
                self.writers[role] = writer
                if not writer.isOpened(): raise RuntimeError('Cannot initialize '+role+' video')
        except Exception:
            for writer in self.writers.values(): writer.release()
            raise
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError('Recording failed: '+self.error)

    def submit(self, index, frames):
        self.check()
        if set(frames) != {'global','wrist'} or index != self.submitted:
            raise ValueError('Recording frame sequence/view mismatch')
        try:
            self.queue.put_nowait((index,{role:frame.copy() for role,frame in frames.items()}))
        except queue.Full:
            raise RuntimeError('Disk writer behind; stop rather than drop frames')
        self.submitted += 1

    def _run(self):
        try:
            while True:
                item = self.queue.get()
                if item is None: break
                index, frames = item
                for role, frame in frames.items():
                    ok, encoded = cv2.imencode('.png', frame, [cv2.IMWRITE_PNG_COMPRESSION,1])
                    if not ok: raise RuntimeError('PNG encoding failed')
                    (self.root/role/f'{index:06d}.png').write_bytes(encoded.tobytes())
                    if role in self.writers:
                        self.writers[role].write(frame)
                self.saved += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            for writer in self.writers.values(): writer.release()

    def close(self):
        if self.thread.is_alive():
            try: self.queue.put(None, timeout=2.)
            except queue.Full: raise RuntimeError('Writer stuck; saved images incomplete')
            self.thread.join(timeout=10.)
            if self.thread.is_alive(): raise RuntimeError('Writer did not finish')
        self.check()
        if self.saved != self.submitted:
            raise RuntimeError('Recording incomplete')
        return {'submitted':self.submitted,'saved_pairs':self.saved,'dropped_frames':0}
