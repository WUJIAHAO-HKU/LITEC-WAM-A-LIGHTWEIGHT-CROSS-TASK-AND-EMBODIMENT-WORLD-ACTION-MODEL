"""Counterfactual input diagnostic only; never returns executable commands to hardware."""
import json
from pathlib import Path
import cv2
import numpy as np
from tape_remote_shadow import RecordedRemotePolicy,JOINTS

def main():
    root=Path(__file__).resolve().parent.parent
    live=root/'probe_output/tape_live_shadow_20260919_a'
    rows=[json.loads(x) for x in (live/'shadow.jsonl').read_text().splitlines()]
    live_states=[x['native_state'] for x in rows[-1]['observations']]
    def load(path):
        raw=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if raw is None:raise ValueError(path)
        return cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    live_views=[[load(live/role/f'{n:06d}.png') for n in range(35,40)] for role in ('global','wrist')]
    recording=root/'recordings/trajectory_20260919_165406'
    demo=[json.loads(x) for x in (recording/'trajectory.jsonl').read_text().splitlines()][:5]
    demo_views=[[load(recording/row['images'][role]) for row in demo] for role in ('right_wrist','front')]
    demo_states=[[row['follower_actual'][side][j] for side in ('left','right') for j in JOINTS] for row in demo]
    jpeg_views=[]
    for stream in live_views:
        converted=[]
        for rgb in stream:
            ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92])
            if not ok:raise RuntimeError('JPEG encode failed')
            converted.append(cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB))
        jpeg_views.append(converted)
    results={}
    client=RecordedRemotePolicy()
    try:
        for name,views,states in [('demo_image_demo_state',demo_views,demo_states),
                ('captured_image_captured_state',live_views,live_states),
                ('captured_image_demo_state',live_views,demo_states),
                ('demo_image_captured_state',demo_views,live_states),
                ('live_global_demo_wrist',[live_views[0],demo_views[1]],live_states),
                ('demo_global_live_wrist',[demo_views[0],live_views[1]],live_states),
                ('live_jpeg92',jpeg_views,live_states)]:
            try:
                actions,reply=client.predict(views,states)
                delta=actions[0]-np.asarray(states[-1])
                results[name]={'first_action_delta':delta.tolist(),'max_abs_delta':float(abs(delta).max())}
            except RuntimeError as exc:
                results[name]={'rejected':True,'error':str(exc)}
            print(name,json.dumps(results[name]),flush=True)
    finally:client.close()
    report={'scope':'Counterfactual diagnostic using saved inputs, never a command source',
            'robot_commands_sent':False,'results':results}
    (live/'start_input_diagnostic.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
