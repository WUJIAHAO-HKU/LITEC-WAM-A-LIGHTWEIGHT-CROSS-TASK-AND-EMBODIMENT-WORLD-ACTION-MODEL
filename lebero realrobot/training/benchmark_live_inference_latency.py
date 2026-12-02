"""Saved full-resolution input latency; no camera/serial imports or writes."""
import argparse,json,time,sys
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from infer_tape_temporal import TimestampedTapeInference
from infer_tape_e2e import load_candidate
from tape_time_alignment import TimestampHistoryBuffer

def make_buffer(folder):
    rows=[json.loads(x) for x in (folder/'control.jsonl').read_text().splitlines()]
    b=TimestampHistoryBuffer()
    for r in rows:
        if r['event']!='observation':continue
        b.add_state(r['host_sample_monotonic'],r['native_state'])
        for role in ('global','wrist'):
            im=cv2.imdecode(np.fromfile(folder/role/f"{r['frame']:06d}.png",dtype=np.uint8),cv2.IMREAD_COLOR)
            cam=r['camera'][role]
            b.add_camera(role,cam['sequence'],cam['received_monotonic'],cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    return b

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(6);cv2.setNumThreads(1)
    e=TimestampedTapeInference.__new__(TimestampedTapeInference)
    e.model,_=load_candidate('probe_output/e2e_tape_20260921/global_consistency_NOT_DEPLOYABLE.pt',
        parent_override='training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',base_override='training/local_runtime/tape_full_precision_step1000.pt')
    e.device='cpu';e.step=2200;e._feature_cache={};e.warmup();b=make_buffer(a.capture);result={};predictions={}
    for mode in ('uncached','prepared'):
        times=[];prep=[]
        for _ in range(25):
            e._feature_cache.clear()
            if mode=='prepared':
                start=time.perf_counter()
                if hasattr(e,'prepare_packets'):
                    e.prepare_packets([(role,packet) for role,stream in b.cameras.items() for packet in stream])
                else:e.predict_buffer(b,now=b.states[-1]['time'])
                prep.append((time.perf_counter()-start)*1000)
            start=time.perf_counter();reply=e.predict_buffer(b,now=b.states[-1]['time']);times.append((time.perf_counter()-start)*1000)
        predictions[mode]=reply['raw_actions']
        result[mode]=dict(median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
                          preparation_median_ms=float(np.median(prep)) if prep else None)
    result['max_native_prediction_difference']=float(np.max(np.abs(predictions['uncached']-predictions['prepared'])))
    result['scope']='Saved full-resolution images. Prepared timing excludes prior encoding; not live transport latency.'
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
