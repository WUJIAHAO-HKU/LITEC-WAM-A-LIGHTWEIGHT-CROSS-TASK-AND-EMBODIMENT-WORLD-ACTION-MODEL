"""Local CPU inference adapter. No serial imports, no motor commands."""
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).with_name('local_runtime')))
from infer_tape_wam import TapeInPolicy


class LocalTapePolicy:
    def __init__(self, checkpoint, threads=2):
        if not 1 <= threads <= 8:
            raise ValueError('Choose one to eight CPU inference threads')
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        self.policy = TapeInPolicy(Path(checkpoint), 'cpu')
        elapsed = self.policy.warmup()
        self.ready = {'ready': True, 'checkpoint': str(Path(checkpoint).resolve()),
                      'checkpoint_step': self.policy.saved['step'], 'backend': 'local_cpu',
                      'threads': threads, 'warmed_up': True, 'warmup_seconds': elapsed,
                      'source_checkpoint': self.policy.saved.get('source_checkpoint'),
                      'robot_commands_sent': False}

    def predict(self, views, states, *, mode='live_shadow'):
        if mode not in ('live_shadow', 'recorded_shadow', 'live_control_proposal'):
            raise ValueError('Unknown inference mode')
        start = time.perf_counter()
        result = self.policy.predict(*views, states)
        elapsed = time.perf_counter()-start
        return result['actions'], {'ok': True, 'mode': mode,
                    'backend': 'local_cpu', 'robot_commands_sent': False,
                    'actions': result['actions'].tolist(),
                    'domain_correction_max_native': result['domain_correction_max_native'],
                    'future_latent_shape': list(result['future_latent'].shape),
                    'inference_seconds': elapsed, 'roundtrip_seconds': elapsed}

    def close(self):
        pass
