"""Read archived dispatch logs. No serial, camera or robot control imports."""
import argparse
import json
from pathlib import Path
import numpy as np

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
NAMES=[s+'/'+j for s in ('left','right') for j in JOINTS]


def stats(values):
    x=np.asarray(values,dtype=float).reshape(-1)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
        p95=float(np.quantile(x,.95)),maximum=float(x.max())) if len(x) else None


def audit_run(folder):
    rows=[json.loads(s) for s in (folder/'control.jsonl').read_text().splitlines() if s.strip()]
    summary=json.loads((folder/'summary.json').read_text())
    if not summary.get('execute_requested') or not summary.get('model_command_cycles',0):return None
    comparisons={r['frame']:r for r in rows if r['event']=='action_comparison'}
    predictions={r['frame']:r for r in rows if r['event']=='prediction'}
    selections={r['frame']:r for r in rows if r['event']=='prefix_selection'}
    attempts={(r['frame'],r['side']):r for r in rows if r['event']=='command_attempt'}
    writes={(r['frame'],r['side']):r for r in rows if r['event']=='command_transmitted'}
    states=sorted((r['host_sample_monotonic'],r['native_state']) for r in rows if r['event']=='independent_state_observation')
    if not states:
        states=sorted((r['host_sample_monotonic'],r['native_state']) for r in rows if r['event']=='observation')
    ts=np.asarray([t for t,q in states]);qs=np.asarray([q for t,q in states])
    commands=[]
    for frame,comp in sorted(comparisons.items()):
        if not all((frame,s) in writes and (frame,s) in attempts for s in ('left','right')):continue
        sent=np.asarray([attempts[(frame,s)]['goal'][j] for s in ('left','right') for j in JOINTS])
        end=max(writes[(frame,s)]['write_completed_monotonic'] for s in ('left','right'))
        begin=min(writes[(frame,s)]['write_started_monotonic'] for s in ('left','right'))
        p=predictions[frame];sel=selections.get(frame,{})
        fresh=np.asarray(p['response']['raw_actions'])[0]
        item=dict(frame=frame,start=begin,end=end,sent=sent,
            selected=np.asarray(comp['raw_action_chunk'])[0],
            logged_sent=np.asarray(comp['sent_goal']),fresh=fresh,
            slot=sel.get('slot',0),cached=sel.get('verified_cached_prefix',False),
            infer_s=p['response']['inference_seconds'],
            ready_to_write=begin-p.get('inference_completed_monotonic',p['logged_monotonic']),
            predicted_input_to_write=end-p['response'].get('input_now',p['logged_monotonic']),
            latest_input_age_end=p['response'].get('oldest_input_age_after_inference_s',0)+end-p.get('inference_completed_monotonic',p['logged_monotonic']))
        commands.append(item)
    commands.sort(key=lambda r:r['start'])
    # A genuine measured sample AFTER dispatch, but BEFORE the next dispatch.
    gaps=[];sample_delays=[]
    for i,c in enumerate(commands):
        at=int(np.searchsorted(ts,c['end'],side='right'))
        next_start=commands[i+1]['start'] if i+1<len(commands) else float('inf')
        if at<len(ts) and ts[at]<next_start and ts[at]-c['end']<.5:
            gaps.append(np.abs(qs[at]-c['sent']));sample_delays.append(ts[at]-c['end'])
    if not commands:return None
    corrections=np.stack([np.abs(c['sent']-c['selected']) for c in commands])
    sent=np.stack([c['sent'] for c in commands]);gap=np.asarray(gaps)
    return dict(run=folder.name,checkpoint=summary.get('checkpoint'),completed_pairs=len(commands),
        advertised_cycles=summary.get('model_command_cycles'),
        command_interval_ms=stats(np.diff([c['start'] for c in commands])*1000),
        inference_ms=stats([c['infer_s']*1000 for c in commands]),
        inference_ready_to_write_ms=stats([c['ready_to_write']*1000 for c in commands]),
        input_anchor_to_write_complete_ms=stats([c['predicted_input_to_write']*1000 for c in commands]),
        latest_input_age_at_write_complete_ms=stats([c['latest_input_age_end']*1000 for c in commands]),
        host_pair_write_ms=stats([(c['end']-c['start'])*1000 for c in commands]),
        selected_to_sent_correction=stats(corrections),
        logged_sent_to_actual_write_max=float(max(abs(c['sent']-c['logged_sent']).max() for c in commands)),
        corrections_by_joint={n:stats(corrections[:,j]) for j,n in enumerate(NAMES)},
        tracking_gap_after_write_before_next_command={n:stats(gap[:,j]) for j,n in enumerate(NAMES)} if len(gap) else {},
        measured_sample_delay_ms=stats(np.asarray(sample_delays)*1000),
        commanded_range={n:float(np.ptp(sent[:,j])) for j,n in enumerate(NAMES)},
        observed_range={n:float(np.ptp(qs[:,j])) for j,n in enumerate(NAMES)},
        slots={str(k):sum(c['slot']==k for c in commands) for k in range(8)},
        deferred_no_write=sum(r['event']=='delivery_deferred_no_writes' for r in rows),
        limitation='Historical checkpoint/control version. SDK write return is not motor acknowledgement. Measured gap is NOT identified actuator latency; no model success claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=[]
    for folder in sorted(a.root.glob('user_inference_20260921_*'),reverse=True):
        if not (folder/'summary.json').exists() or not (folder/'control.jsonl').exists():continue
        r=audit_run(folder)
        if r:result.append(r)
        if len(result)>=3:break
    out=dict(robot_commands_sent=False,runs=result,
        scope='Read-only archived logs. No current hardware, exposure timestamps or new-model physical response measurement.')
    with a.output.open('x') as f:json.dump(out,f,indent=2)
    for r in result:
        print(r['run'],'cycles',r['completed_pairs'],'correction_max',r['selected_to_sent_correction']['maximum'],
            'interval',r['command_interval_ms'],'input_to_write',r['input_anchor_to_write_complete_ms'])


if __name__=='__main__':main()
