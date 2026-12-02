"""Re-render the fixed successful cabinet episode with passive publication cameras."""
import os
import re
import sys
from pathlib import Path
import run_phase1048_rlbench_slide_confirmed_release_gate as source

root=Path('/root/blockdata/SparseRoute-WAM-Paper')
out=root/'results/paper_cabinet_terminal_20260921_v3'
runner=source.runner
runner.TASKS=('slide_cabinet_open',)
runner.SEEDS=(730072,)
original=runner.evaluation_shell

def evaluation_shell(*args):
    command=original(*args)
    command=command.replace('controlvla_eval/run_rlbench_eval.py','controlvla_eval/run_cabinet_paper_eval_20260921.py')
    # A new qualitative rollout, not a claimed byte-identical replay or a new
    # quantitative trial: the renderer changed with server/GPU migration.
    command=re.sub(r' --state-bank-root \S+', '', command)
    return command+' --video-image-size 512 --video-camera over_shoulder_left'

runner.evaluation_shell=evaluation_shell
os.environ['LITEC_CABINET_PAPER_FRAMES']=str(out/'frames')
sys.argv=[sys.argv[0],'--adapter',str(root/'results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt'),
    '--out',str(out),'--parallel','1','--port-base','54320','--display-base','37320','--compute-threads','1']
runner.main()
