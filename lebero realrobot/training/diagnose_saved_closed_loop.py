"""Offline evidence audit. No serial/camera/network access, no model/robot writes.

Run with --root <realrobot> --output <new-directory>. Historical host receipt
timestamps are not camera exposure times. Goals and same-row measured positions
are intentionally NOT treated as simultaneous execution/response observations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
NAMES = [s+'/'+j for s in ('left','right') for j in JOINTS]


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def stats(x):
    x = np.asarray(x, dtype=float).ravel()
    return dict(n=len(x), median=float(np.median(x)), p95=float(np.quantile(x,.95)),
                max=float(np.max(x)), mean=float(np.mean(x))) if len(x) else None


def pose(row,key):
    return [row[key][s][j] for s in ('left','right') for j in JOINTS]


def trial(folder):
    rows=read(folder/'control.jsonl'); summary=json.loads((folder/'summary.json').read_text())
    obs={r['frame']:r for r in rows if r['event']=='observation'}
    preds={r['frame']:r for r in rows if r['event']=='prediction'}
    commands={}; transmitted=set()
    for r in rows:
        if r['event']=='command_attempt': commands.setdefault(r['frame'],{})[r['side']]=r
        if r['event']=='command_transmitted': transmitted.add((r['frame'],r['side']))
    complete={i:c for i,c in commands.items() if all((i,s) in transmitted for s in ('left','right'))}
    ts=np.array([r['host_sample_monotonic'] for r in obs.values()])
    trace=[]
    for i,p in preds.items():
        o=obs[i]; q=np.array(o['native_state']); pred=np.array(p['response']['actions'])[0]
        row=dict(frame=i,t_ms=round((o['host_sample_monotonic']-ts[0])*1000,3),
                 actual=q.tolist(),predicted_first=pred.tolist(),first_delta=(pred-q).tolist(),
                 inference_ms=1000*p['response']['inference_seconds'],sent=None,
                 camera_age_at_observation_ms={s:1000*(o['host_sample_monotonic']-v['received_monotonic']) for s,v in o['camera'].items()})
        if i in complete:
            sent=np.array([complete[i][s]['goal'][j] for s in ('left','right') for j in JOINTS])
            row.update(sent=sent.tolist(),prediction_to_command=(pred-sent).tolist(),
                       contact={s:complete[i][s]['contact'] for s in ('left','right')})
            for lag in (1,2):
                if i+lag in obs:
                    nxt=obs[i+lag]
                    row['next_'+str(lag)+'_actual']=nxt['native_state']
                    row['next_'+str(lag)+'_goal_gap']=(np.array(nxt['native_state'])-sent).tolist()
                    row['next_'+str(lag)+'_sample_elapsed_ms']=1000*(nxt['host_sample_monotonic']-o['host_sample_monotonic'])
                    # Command lies after inference and before next observation.
                    # This is an upper bound on time available, NOT measured actuator latency.
                    row['next_'+str(lag)+'_post_inference_budget_upper_ms']=row['next_'+str(lag)+'_sample_elapsed_ms']-row['inference_ms']
        trace.append(row)
    e=[r for r in trace if r['sent'] is not None]
    return dict(name=folder.name,checkpoint=summary['checkpoint'],observation_frames=len(obs),
        completed_command_cycles=len(e),failure=summary['failure'],trace=trace,
        interval_ms=stats(np.diff(ts)*1000),inference_ms=stats([r['inference_ms'] for r in trace]),
        maximum_prediction_to_command=stats([abs(v) for r in e for v in r['prediction_to_command']]),
        next_sample_tracking_gap=stats([abs(v) for r in e for v in r.get('next_1_goal_gap',[])]),
        precise_command_timestamps=False,closed_loop_task_success_established=False,
        all_measured=[dict(frame=i,t_ms=round((r['host_sample_monotonic']-ts[0])*1000,3),actual=r['native_state']) for i,r in obs.items()])


def demonstration(folder):
    rows=read(folder/'trajectory.jsonl')
    q=np.array([pose(r,'follower_actual') for r in rows]); a=np.array([pose(r,'follower_goal') for r in rows])
    t=np.array([r['sampled_monotonic'] for r in rows])
    # Compare identical goal indices over a common range for all diagnostic lags.
    # No relabelling; future controls can intervene at lag >= 2.
    m=len(rows)-5; lag=[]
    for k in range(6):
        err=np.abs(q[k:k+m]-a[:m])
        lag.append(dict(rows=k,median_sample_offset_ms=float(np.median(t[k:k+m]-t[:m])*1000),
            joint_mae=err.mean(0).tolist(),all_mae=float(err.mean())))
    gap=np.abs(q-a)
    worst=np.unravel_index(gap.argmax(),gap.shape)
    cameras={}
    for role in rows[0]['camera']:
        valid=[r for r in rows if role in r.get('camera',{})]
        age=[1000*(r['sampled_monotonic']-r['camera'][role]['captured_monotonic']) for r in valid]
        cameras[role]=dict(host_receipt_age_ms=stats(age),negative_age_rows=sum(x<-.001 for x in age))
    return dict(name=folder.name,frames=len(rows),duration_s=float(t[-1]-t[0]),interval_ms=stats(np.diff(t)*1000),
        same_row_goal_state_gap_mae=gap.mean(0).tolist(),lag_sweep=lag,
        max_same_row_gap=dict(frame=int(worst[0]),joint=NAMES[worst[1]],gap=float(gap[worst]),t=rows[worst[0]]['t']),
        event_count=sum(bool(r.get('events')) for r in rows),cameras=cameras,
        precise_read_rows=sum('follower_read_completed_monotonic' in r for r in rows),
        precise_write_rows=sum('goal_write_started_monotonic' in r for r in rows),
        scope='Human demonstration; not autonomous closed-loop predictions. Lag sweep is descriptive, not identified physical delay.')


def sheet(cells,output):
    # Assemble unmodified recorded RGB panels; no generated/imagined frames.
    width=420;height=350;columns=3
    im=Image.new('RGB',(width*columns,height*((len(cells)+columns-1)//columns)), 'white')
    d=ImageDraw.Draw(im)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for n,(path,label) in enumerate(cells):
        src=Image.open(path).convert('RGB');src.thumbnail((width-12,height-45))
        x=(n%columns)*width;y=(n//columns)*height
        im.paste(src,(x+6,y+35));d.text((x+6,y+5),label,font=font,fill='black')
    im.save(output)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(exist_ok=False,parents=True)
    trials=[trial(f) for f in sorted((args.root/'recordings').glob('tape_model_closedloop_qualification_*')) if (f/'control.jsonl').exists()]
    demos=[demonstration(args.root/'recordings'/('trajectory_20260919_'+s)) for s in ('154233','165240','165406','225720')]
    shadow=[]
    for name in ('protected_temporal_live_20260920_180106','photometric_temporal_live_20260920_180649','motion_temporal_live_20260920_181350'):
        f=args.root/'probe_output'/name
        if not (f/'temporal_shadow.jsonl').exists():continue
        rs=read(f/'temporal_shadow.jsonl');rs=[r for r in rs if 'raw_actions' in r]
        sm=json.loads((f/'summary.json').read_text())
        lo=np.array([-100]*5+[0]+[-100]*5+[0]); peaks=[];first=[]
        for r in rs:
            a=np.array(r['raw_actions']);over=np.maximum(np.maximum(lo-a,a-100),0)
            peaks.append(float(over.max()));first.append(float(over[0].max()))
        shadow.append(dict(name=name,scope='Saved historical read-only proposals, not latest checkpoint',summary=sm,
             first_action_violations=sum(v>1e-6 for v in first),any_horizon_violations=sum(v>1e-6 for v in peaks),
             first_action_overshoot=stats(first),chunk_overshoot=stats(peaks),
             inference_ms=stats([r['inference_seconds']*1000 for r in rs]),
             delivery_age_ms=stats([r['oldest_input_age_at_delivery_s']*1000 for r in rs if 'oldest_input_age_at_delivery_s' in r])))
    report=dict(scope='Saved-recording diagnosis only; no robot I/O, training, deployment, or success-rate measurement',
        units='Calibration-native units, not degrees or millimetres; gripper range 0..100',
        joints=NAMES,trials=trials,demonstrations=demos,historical_readonly=shadow)
    (args.output/'telemetry_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    f=args.root/'recordings'/'tape_model_closedloop_qualification_20260919_c'
    sheet([(f/role/f'{i:06d}.png',f'trial C | {role} | frame {i}') for role in ('global','wrist') for i in (9,12,15)],args.output/'executed_trial_views.jpg')
    cells=[]
    for episode,frames in [('225720',(230,239,248)),('165240',(164,170,177))]:
        f=args.root/'recordings'/('trajectory_20260919_'+episode);rs=read(f/'trajectory.jsonl')
        for role in ('right_wrist','front'):
            for i in frames:cells.append((f/rs[i]['images'][role],f'{episode} | saved {role} | {i}'))
    sheet(cells,args.output/'demo_error_windows.jpg')
    print(json.dumps(dict(trials=[{k:t[k] for k in ('name','completed_command_cycles','failure','inference_ms','maximum_prediction_to_command','next_sample_tracking_gap')} for t in trials],
        demos=[dict(name=d['name'],lag_mae=[round(x['all_mae'],4) for x in d['lag_sweep']],worst=d['max_same_row_gap']) for d in demos],shadow=shadow),indent=2))


if __name__=='__main__':main()
