"""Compare same-window offline stage/feedback reports, keeping rejected trials."""
import argparse
import json
from pathlib import Path


def compare(before, after):
    if before['history_profile'] != after['history_profile'] or before['window_pairs'] != after['window_pairs']:
        raise ValueError('History profile or actual windows differ')
    a,b=(r['variants']['feedback_on'] for r in (before,after))
    result=dict(scope='Matched archived RGB and expert states. Training fit only; no hardware success claim.',
        before_checkpoint=before['checkpoint'],after_checkpoint=after['checkpoint'],
        history_profile=before['history_profile'],windows=len(before['window_pairs']),robot_commands_sent=False,
        before_all=a['all'],after_all=b['all'],before_tail=a['tail'],after_tail=b['tail'],stages={})
    for name in a['stages']:
        x,y=a['stages'][name],b['stages'][name]
        if x['windows'] != y['windows']:raise ValueError('Different stage membership')
        result['stages'][name]=dict(before=x,after=y,
            chunk_reduction_percent=100*(1-y['chunk_mae']/x['chunk_mae']),
            gripper_reduction_percent=100*(1-y['gripper_mae']/x['gripper_mae']),
            maximum_change=y['maximum']-x['maximum'])
    result['same_weight_feedback_after']=dict(on=b,off=after['variants']['feedback_off'])
    if 'per_episode_stages' in a and 'per_episode_stages' in b:
        result['per_episode_stages']={}
        for episode,stages in a['per_episode_stages'].items():
            result['per_episode_stages'][episode]={}
            for name,x in stages.items():
                y=b['per_episode_stages'][episode][name]
                if x['windows']!=y['windows']:raise ValueError('Different episode-stage membership')
                result['per_episode_stages'][episode][name]=dict(before=x,after=y)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('before','after','output'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args();r=compare(json.loads(args.before.read_text()),json.loads(args.after.read_text()))
    with args.output.open('x') as f:json.dump(r,f,indent=2)
    print('all chunk',r['before_all']['chunk_mae'],r['after_all']['chunk_mae'])
    for name,m in r['stages'].items():print(name,m['before']['chunk_mae'],m['after']['chunk_mae'],m['chunk_reduction_percent'],'max',m['before']['maximum'],m['after']['maximum'])


if __name__=='__main__':main()
