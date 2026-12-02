import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace
from infer_tape_temporal import TimestampedTapeInference
from tape_time_alignment import TimestampHistoryBuffer

class FakePolicy(nn.Module):
    def __init__(self):
        super().__init__();self.base=SimpleNamespace(backbone=SimpleNamespace(visual=SimpleNamespace(net=nn.AdaptiveAvgPool2d((4,4)))))
    def forward(self,v,state,task,sp,dt):
        return v[:,-1,0,0,None,None].expand(-1,8,12)*.01,{}

class Tests(unittest.TestCase):
    def setUp(self):
        self.engine=TimestampedTapeInference.__new__(TimestampedTapeInference)
        self.engine.model=FakePolicy();self.engine.device='cpu';self.engine.step=1;self.engine._feature_cache={}
        self.buffer=TimestampHistoryBuffer();rng=np.random.default_rng(1)
        for i in range(6):
            when=1+i*.094;self.buffer.add_state(when,[0]*5+[50]+[0]*5+[50])
            for role in ('global','wrist'):
                self.buffer.add_camera(role,i,when,rng.integers(0,255,(48,64,3),dtype=np.uint8))

    def test_incremental_cache_preserves_prediction_and_receipts(self):
        now=self.buffer.states[-1]['time']
        cold=self.engine.predict_buffer(self.buffer,now=now,clock=lambda:now)
        self.engine._feature_cache.clear()
        stamps=[p['time'] for p in self.buffer.cameras['global']]
        for i in range(6):
            result=self.engine.prepare_packets([(r,self.buffer.cameras[r][i]) for r in ('global','wrist')])
            self.assertEqual(result['encoded_packets'],2)
        hot=self.engine.predict_buffer(self.buffer,now=now,clock=lambda:now)
        np.testing.assert_allclose(cold['raw_actions'],hot['raw_actions'],atol=1e-5)
        self.assertEqual(hot['encoding']['encoded_packets'],0)
        self.assertEqual(stamps,[p['time'] for p in self.buffer.cameras['global']])

    def test_cached_features_do_not_make_expired_frames_fresh(self):
        now=self.buffer.states[-1]['time']
        self.engine.predict_buffer(self.buffer,now=now,clock=lambda:now)
        with self.assertRaisesRegex(ValueError,'Stale'):
            self.engine.predict_buffer(self.buffer,now=now+.151,clock=lambda:now+.151)

    def test_expiry_during_model_is_still_rejected(self):
        now=self.buffer.states[-1]['time'];ticks=iter([now,now+.151])
        result=self.engine.predict_buffer(self.buffer,now=now,clock=lambda:next(ticks))
        self.assertFalse(result['post_inference_freshness_passed'])
        self.assertGreater(result['oldest_input_age_after_inference_s'],.15)

if __name__=='__main__':unittest.main()
