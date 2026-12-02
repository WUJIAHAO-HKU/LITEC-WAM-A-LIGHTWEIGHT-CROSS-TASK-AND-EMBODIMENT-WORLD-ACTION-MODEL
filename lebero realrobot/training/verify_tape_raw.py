"""Cold-load the fitted model and compare raw RGB inference with cached features."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import normalize, denormalize, JOINTS, SIDES
from multitask_data import RealDataset
from train_multitask import load_policy


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'checkpoint', 'data-root', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = RealDataset(args.cache)
    model, _ = load_policy(args.checkpoint)
    model.eval()
    checks = []
    for i, ep in enumerate(data.episodes):
        info = data.payload['manifest']['episodes'][i]
        folder = args.data_root/ep['recording']
        rows = [json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
        for frame in (data.c-1, len(rows)//2, len(rows)-data.h-1):
            history = rows[frame-data.c+1:frame+1]
            features = []
            for role in info['views']:
                images = []
                for row in history:
                    bgr = cv2.imdecode(np.fromfile(folder/row['images'][role], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError('Unreadable image')
                    images.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (64,64), interpolation=cv2.INTER_AREA))
                rgb = torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2).float()/127.5-1
                features.append(model.backbone.visual(rgb))
            v = torch.stack(features, 1)[None]
            s = normalize(torch.tensor([[row['follower_actual'][side][joint] for side in SIDES for joint in JOINTS]
                                        for row in history], device='cuda'))[None]
            task = torch.tensor([ep['task_id']], device='cuda')
            pred, world = model.paired_prediction(v, s, task)
            cv, cs, ct, *_ = data.batch([(i, frame)])
            expected, _ = model.paired_prediction(cv, cs, ct)
            difference = (denormalize(pred)-denormalize(expected)).abs().max().item()
            if difference > .05 or not torch.isfinite(pred).all() or not torch.isfinite(world['future']).all():
                raise AssertionError(f'Invalid raw inference: {difference}')
            checks.append({'recording':ep['recording'], 'frame':frame, 'max_native_difference':difference,
                           'max_normalized_action_abs':pred.abs().max().item()})
    report = {'checks':checks, 'passed':True, 'robot_commands_sent':False,
              'scope':'Numerical inference consistency only; physical execution has not been validated.'}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
