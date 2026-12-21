"""Launch the isolated offline temporal experiment on the Linux training host."""
import argparse
import subprocess
import sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--name',default='tape_temporal_20260920_v1')
p.add_argument('--steps',type=int,default=2000)
a=p.parse_args()
if Path(a.name).name!=a.name:raise ValueError('Name must be a single path component')
r=a.root/'training';out=r/a.name;log=r/(a.name+'.log')
if out.exists() or log.exists():raise FileExistsError('Experiment already exists')
b=r/'tape_four_episodes_225720_v1'
cmd=[sys.executable,'-u',str(r/'train_tape_temporal.py'),
     '--source',str(r/'tape_joint_scene_repair_20260920_v1/fit/last.pt'),
     '--cache',str(b/'real_cache.pt'),'--spatial',str(b/'spatial.pt'),
     '--data-root',str(a.root/'data'),'--output',str(out),'--steps',str(a.steps)]
with log.open('x') as f:
    child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                           cwd=r,start_new_session=True,close_fds=True)
print('PID',child.pid,'LOG',log,flush=True)
