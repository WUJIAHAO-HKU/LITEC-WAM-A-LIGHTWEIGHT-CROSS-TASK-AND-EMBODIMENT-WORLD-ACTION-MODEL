import argparse
import subprocess
import sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--name',default='tape_temporal_boundary_20260920_v1')
p.add_argument('--protected',action='store_true')
p.add_argument('--scene',type=Path)
p.add_argument('--margin',type=float,default=.25)
p.add_argument('--appearance-consistency',type=float,default=0.)
p.add_argument('--motion-prior',action='store_true')
p.add_argument('--motion-fraction',type=float,default=.9)
p.add_argument('--hard-samples',type=int,default=0)
a=p.parse_args()
if Path(a.name).name!=a.name:raise ValueError('Invalid experiment name')
r=a.root/'training';b=r/'tape_four_episodes_225720_v1';parent=r/'tape_temporal_20260920_v3'
log=r/(a.name+'.log')
if log.exists() or (r/a.name).exists():raise FileExistsError(a.name)
script='repair_temporal_protected_scene.py' if a.protected else 'repair_tape_temporal_boundary.py'
cmd=[sys.executable,'-u',str(r/script),
     '--adapter',str(parent/'last_adapter_NOT_DEPLOYABLE.pt'),
     '--scene',str(a.scene or parent/'live_175100_UNLABELLED.pt'),
     '--cache',str(b/'real_cache.pt'),'--spatial',str(b/'spatial.pt'),
     '--data-root',str(a.root/'data'),'--output',str(r/a.name)]
if a.protected:cmd+=['--margin',str(a.margin),'--appearance-consistency',str(a.appearance_consistency)]
if a.motion_prior:cmd+=['--motion-prior']
if a.protected:cmd+=['--motion-fraction',str(a.motion_fraction)]
if a.protected:cmd+=['--hard-samples',str(a.hard_samples)]
with log.open('x') as f:
    child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                           cwd=r,start_new_session=True,close_fds=True)
print('PID',child.pid,'LOG',log,flush=True)
