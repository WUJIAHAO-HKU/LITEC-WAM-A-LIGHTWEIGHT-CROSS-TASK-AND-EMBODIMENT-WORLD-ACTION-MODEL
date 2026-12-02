"""Offline throughput/numerical-parity benchmark, NOT a rollout or timing replay."""
import sys,json,time
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_time_alignment import TimestampHistoryBuffer


def main():
    cv2.setNumThreads(1)
    policy=CandidateTrialPolicy(ROOT/'probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt',
        ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    folder=ROOT/'probe_output/readonly_delivery_budget_20260921_fix1'
    obs=[json.loads(line) for line in (folder/'control.jsonl').read_text().splitlines()
         if json.loads(line)['event']=='observation'][6:11]
    b=TimestampHistoryBuffer()
    for i,o in enumerate(obs):
        stamp=1000.+i*.094  # Synthetic timing for a numerical benchmark only.
        b.add_state(stamp,o['native_state'])
        for role in ('global','wrist'):
            im=cv2.imdecode(np.fromfile(folder/role/f"{o['frame']:06d}.png",np.uint8),cv2.IMREAD_COLOR)
            b.add_camera(role,i,stamp,cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    rows=[];reference=None
    for threads in (6,1,2,4,6):
        torch.set_num_threads(threads);policy.engine.warmup()
        timings=[];diffs=[]
        for i in range(35):
            policy.engine._feature_cache.clear()  # Charge the complete 10-image encoding cost.
            t=time.perf_counter()
            result=policy.engine.predict_buffer(b,now=stamp)
            elapsed=time.perf_counter()-t
            if reference is None:reference=result['raw_actions'].copy()
            if i>=5:
                timings.append(elapsed)
                diffs.append(float(np.max(abs(result['raw_actions']-reference))))
        rows.append(dict(threads=threads,median_ms=1000*float(np.median(timings)),
                         p95_ms=1000*float(np.quantile(timings,.95)),max_action_difference=max(diffs)))
    report=dict(scope='Offline CPU benchmark; synthetic timestamps; no robot access',rows=rows)
    (ROOT/'probe_output/tape_cpu_threads_20260921.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report));policy.close()


if __name__=='__main__':main()
