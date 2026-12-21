"""Saved-camera raw proposal audit. No camera, serial, or robot commands."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from multitask_data import RealDataset
from tape_temporal_data import TemporalData
from tape_e2e import task_pairs, forward_rgb
from infer_tape_e2e import load_candidate
from audit_tape_e2e_stress import perturb
from validate_command_future_feedback import metrics

JOINTS = [side + '/' + joint for side in ('left', 'right') for joint in
          ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')]
STRESS = ('dimmer', 'brighter', 'global_shift', 'wrist_shift', 'global_dim', 'wrist_dim')


class SavedScenes:
    def __init__(self):
        root = Path(__file__).resolve().parent
        cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
        self.review = json.loads((root / 'tape_e2e_data_review.json').read_text())
        self.root = (root / cfg['data_root']).resolve()
        self.data = RealDataset((root / cfg['cache']).resolve(), device='cuda')
        self.temporal = TemporalData(self.data, self.root)
        self.pairs = {p: task_pairs(sorted(v), self.data.episodes, self.review, self.data.h)
                      for p, v in self.temporal.plans.items()}
        self.anchors = [(i, t) for i, ep in enumerate(self.data.episodes)
                        for t in self.review['episodes'][ep['recording']]['interaction_anchors']
                        if (i, t) in self.temporal.plans['recorded']]
        self.pixels = {}

    def batch(self, pairs, profile='recorded'):
        images, states, times, tasks, targets = [], [], [], [], []
        for i, t in pairs:
            ep = self.data.episodes[i]
            assert ep['mapping'] == self.review['physical_views']
            plan = self.temporal.plans[profile][(i, t)]
            views = []
            for vi, (role, indices) in enumerate(zip(('global', 'wrist'), plan['camera'])):
                frames = []
                for idx in indices:
                    key = (i, vi, idx)
                    if key not in self.pixels:
                        path = self.root / ep['recording'] / self.temporal.rows[i][idx]['images'][ep['mapping'][role]]
                        im = cv2.imread(str(path))
                        if im is None:
                            raise ValueError(str(path))
                        im = cv2.cvtColor(cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                        self.pixels[key] = torch.from_numpy(im).permute(2, 0, 1)
                    frames.append(self.pixels[key])
                views.append(torch.stack(frames))
            images.append(torch.stack(views, 1))
            states.append(ep['state'][plan['state']])
            times.append(plan['timing'])
            tasks.append(ep['task_id'])
            targets.append(ep['action'][t:t+self.data.h])
        return (torch.stack(images).cuda(), torch.stack(states), torch.tensor(tasks, device='cuda'),
                torch.tensor(times, device='cuda', dtype=torch.float32), torch.stack(targets))

    @torch.no_grad()
    def audit(self, model, profiles=None, stress=True, stress_all=False):
        result = {'scope': 'Saved training demonstrations; raw unclipped predictions. Not independent validation or robot success.',
                  'robot_commands_sent': False, 'profiles': {}, 'stress': {}}
        for profile in (profiles or self.pairs):
            pairs = self.pairs[profile]
            predictions, targets, entries = [], [], []
            for start in range(0, len(pairs), 32):
                selected = pairs[start:start+32]
                rgb, state, task, dt, target = self.batch(selected, profile)
                pred = forward_rgb(model, rgb, state, task, dt)[0]
                if not torch.isfinite(pred).all():
                    raise ValueError('Nonfinite raw model output')
                predictions.append(pred)
                targets.append(target)
                scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
                offset = pred.new_tensor([0]*5+[50]+[0]*5+[50])
                for b, h, j in (pred.abs() > 1+1e-7).nonzero().tolist():
                    i, t = selected[b]
                    entries.append(dict(episode=i, recording=self.data.episodes[i]['recording'], frame=t,
                                        time=float(self.temporal.rows[i][t]['t']), horizon=h, joint=JOINTS[j], joint_index=j,
                                        prediction_native=float(pred[b,h,j]*scale[j]+offset[j]),
                                        target_native=float(target[b,h,j]*scale[j]+offset[j]),
                                        measured_native=float(state[b,-1,j]*scale[j]+offset[j]),
                                        overshoot_native=float((pred[b,h,j].abs()-1)*scale[j])))
            pred, target = torch.cat(predictions), torch.cat(targets)
            r = metrics(pred, target)
            r.update(windows=len(pairs), violations=entries, target_violating_chunks=metrics(target,target)['violating_chunks'])
            result['profiles'][profile] = r
        if stress:
            pairs = self.pairs['recorded'] if stress_all else self.anchors
            for kind in STRESS:
                pp, tt = [], []
                for start in range(0, len(pairs), 32):
                    rgb, state, task, dt, target = self.batch(pairs[start:start+32])
                    pp.append(forward_rgb(model, perturb(rgb,kind),state,task,dt)[0])
                    tt.append(target)
                result['stress'][kind] = dict(windows=len(pairs), **metrics(torch.cat(pp),torch.cat(tt)))
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stress-all', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model, _ = load_candidate(a.checkpoint,'cuda')
    scenes = SavedScenes()
    report = scenes.audit(model,stress_all=a.stress_all)
    report['checkpoint'] = str(a.checkpoint)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({p:{k:r[k] for k in ('windows','violating_chunks','max_overshoot','target_violating_chunks')}
                      for p,r in report['profiles'].items()}),flush=True)
    print(json.dumps(report['profiles']['recorded']['violations']),flush=True)


if __name__ == '__main__':
    main()
