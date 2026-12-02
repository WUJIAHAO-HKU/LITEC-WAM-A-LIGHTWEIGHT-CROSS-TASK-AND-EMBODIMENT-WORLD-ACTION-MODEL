"""One final sealed-test comparison; offline errors never become real success rates."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from train_multitask import load_policy,evaluate
from multitask_data import RealDataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    output=args.run/'final_test_comparison.json'
    if output.exists(): raise FileExistsError('Test already evaluated; preserve this result instead of tuning on it')
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    data=RealDataset(args.run/'real_cache.pt')
    # A task-matched real-resampling control was added before any test results
    # were read. Wait for that finite job rather than comparing a task mix confound.
    generation=json.loads((args.run/'synthetic'/'report.json').read_text())
    if generation['training_windows']:
        deadline=time.monotonic()+1800
        while not (args.run/'task_matched_controls.done').exists():
            if time.monotonic()>deadline: raise TimeoutError('Matched controls not complete')
            time.sleep(5)
    records=[]
    for method in ('teacher','real_continued','task_matched_real','self_trained'):
        for seed in range(3):
            path=args.run/f'{method}_s{seed}'/'best.pt'
            if not path.exists(): continue
            model,saved=load_policy(path)
            metrics=evaluate(model,data,'test')
            records.append({'method':method,'seed':seed,'checkpoint':str(path),
                            'selected_step':saved['step'],'test_metrics':metrics})
            print('TEST '+json.dumps(records[-1]),flush=True)
            del model; torch.cuda.empty_cache()
    summary={}
    for method in ('teacher','real_continued','task_matched_real','self_trained'):
        selected=[r for r in records if r['method']==method]
        if not selected: continue
        summary[method]={}
        for task in [ep['task'] for ep in data.episodes]+['macro']:
            summary[method][task]={key:{'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1)) if len(values)>1 else None}
                                  for key in ('action','gripper','first','world','state','endpoint')
                                  for values in [[r['test_metrics'][task][key] for r in selected]]}
    reported=data.payload['manifest']['reported_real_robot_results']
    result={'schema':'litec-wam.three-task-experiment.v1','records':records,'seed_summary':summary,
            'real_robot_results':reported,
            'caveats':['One demonstration per task, not independent-episode testing.',
                       'No generated sample is a verified successful trial.',
                       'User-reported robot counts are not results for newly trained checkpoints.',
                       'Offline synthetic-data benefit, if any, still requires matched real-world validation.']}
    output.write_text(json.dumps(result,indent=2))
    print('COMPLETE '+str(output),flush=True)


if __name__=='__main__': main()
