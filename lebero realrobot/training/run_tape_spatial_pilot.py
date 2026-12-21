"""Resource-gated spatial-adapter pilot and saved-observation diagnostics only."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_spatial_20260919_v1'
STATUS=ROOT/'tape_spatial_pilot_status.json'


def update(data):
    data.update(timestamp_unix=time.time(),robot_commands_sent=False)
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(STATUS)


def main():
    if RUN.exists():raise FileExistsError(RUN)
    deadline=time.monotonic()+6*3600
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free>=4500 and shutil.disk_usage(ROOT).free>=8*1024**3:break
        update({'state':'waiting_for_resources','gpu_free_mib':free})
        if time.monotonic()>deadline:raise TimeoutError('Other projects left untouched; resource wait expired')
        time.sleep(30)
    parent=ROOT/'tape_precision_20260919_v1/best.pt'
    cmd=[sys.executable,str(ROOT/'train_tape_spatial.py'),'--cache',str(ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'),
        '--spatial',str(ROOT/'tape_spatial_maps_20260919.pt'),'--resume',str(parent),'--output',str(RUN),
        '--steps','8000','--batch','128','--eval-every','500']
    with (ROOT/'tape_spatial_20260919_v1.log').open('x') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        update({'state':'training','pid':proc.pid})
        code=proc.wait()
    if code:
        update({'state':'training_failed','returncode':code});raise RuntimeError('Inspect logs; no automatic promotion')
    for name in ('tape_precision_live_shadow_c','tape_live_shadow_20260919_a'):
        update({'state':'saved_observation_diagnostic','scene':name})
        cmd=[sys.executable,str(ROOT/'evaluate_tape_saved_start.py'),'--scene',str(ROOT/name),
            '--checkpoint',str(parent),'--checkpoint',str(RUN/'best.pt'),
            '--output',str(RUN/(name+'_comparison.json'))]
        with (RUN/(name+'_comparison.log')).open('x') as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    update({'state':'pilot_complete_requires_review','checkpoint':str(RUN/'best.pt'),
        'real_world_success':'NOT EVALUATED','automatic_deployment':False})


if __name__=='__main__':main()
