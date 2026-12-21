"""Offline replay of recorded real camera/state streams. NO hardware I/O."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from infer_tape_e2e import load_candidate
from cache_timestamped_shadow import read_capture_rows
from tape_time_alignment import TimestampHistoryBuffer
from so101_wam import normalize
from tape_e2e import forward_rgb
from tape_input_quality import validate_rgb_visibility


def capture_inputs(folder):
    buffer = TimestampHistoryBuffer()
    frames, states, timing, ids, rejected = [], [], [], [], {}
    quality_failures = []
    images = {}
    for row in read_capture_rows(folder):
        if row.get('motor_writes_sent') is not False:
            raise ValueError('Expected read-only capture')
        for role,cam in row['camera'].items():
            key = (role,cam['sequence'])
            if key not in images:
                path = folder/role/f"{row['frame']:06d}.png"
                im = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
                if im is None:
                    raise ValueError(str(path))
                im = cv2.cvtColor(cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                images[key] = torch.from_numpy(im).permute(2,0,1)
            buffer.add_camera(role,cam['sequence'],cam['received_monotonic'],key)
        buffer.add_state(row['host_sample_monotonic'],row['native_state'])
        try:
            plan = buffer.aligned(row['host_sample_monotonic'])
        except ValueError as exc:
            name = str(exc)
            rejected[name] = rejected.get(name,0)+1
            continue
        view = [torch.stack([images[buffer.cameras[role][i]['payload']] for i in plan['camera_indices'][role]])
                for role in ('global','wrist')]
        for role,stream in zip(('global','wrist'),view):
            try:
                validate_rgb_visibility(stream[-1].permute(1,2,0).numpy(),role)
            except ValueError as exc:
                quality_failures.append(dict(frame=row['frame'],reason=str(exc)))
        frames.append(torch.stack(view,1))
        states.append(normalize(torch.tensor([buffer.states[i]['payload'] for i in plan['state_indices']])))
        timing.append(torch.tensor(plan['timing']))
        ids.append(row['frame'])
    if not frames:
        raise ValueError('No valid causal observation histories: '+str(folder))
    return dict(rgb=torch.stack(frames),state=torch.stack(states),timing=torch.stack(timing),frames=ids,
                capture=str(folder),rejections=rejected,has_action_labels=False,
                image_quality_failures=quality_failures)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--parent',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--captures',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--export-inputs',type=Path)
    p.add_argument('--device',default='cpu')
    a = p.parse_args()
    if a.output.exists() or (a.export_inputs and a.export_inputs.exists()):
        raise FileExistsError('Output already exists')
    torch.set_num_threads(6 if a.device=='cpu' else 2)
    cv2.setNumThreads(1)
    model,pack = load_candidate(a.checkpoint,a.device,a.parent,a.base)
    results,inputs = {},[]
    for folder in a.captures:
        capture = capture_inputs(folder)
        inputs.append(capture)
        predictions,times = [],[]
        with torch.inference_mode():
            for i in range(len(capture['frames'])):
                rgb,state,dt = [capture[k][i:i+1].to(a.device) for k in ('rgb','state','timing')]
                if a.device.startswith('cuda'):
                    torch.cuda.synchronize()
                started = time.perf_counter()
                pred = forward_rgb(model,rgb,state,torch.ones(1,dtype=torch.long,device=a.device),dt)[0].cpu()
                times.append((time.perf_counter()-started)*1000)
                if not torch.isfinite(pred).all():
                    raise ValueError('Nonfinite raw actions')
                predictions.append(pred)
        pred = torch.cat(predictions)
        scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
        offset = pred.new_tensor([0]*5+[50]+[0]*5+[50])
        bad = (pred.abs()>1+1e-7).any((1,2))
        result = dict(windows=len(pred),violating_chunks=int(bad.sum()),
                      max_overshoot_native=float(((pred.abs()-1).relu()*scale).max()),
                      violating_frames=[capture['frames'][i] for i in bad.nonzero().flatten().tolist()],
                      first_proposal_delta_native_max=float(((pred[:,0]-capture['state'][:,-1]).abs()*scale).max()),
                      latency_ms=dict(median=float(np.median(times[5:])),p95=float(np.quantile(times[5:],.95))),
                      rejections=capture['rejections'],has_action_labels=False,
                      image_quality_failures=capture['image_quality_failures'],
                      action_chunks_native=(pred*scale+offset).tolist(),frames=capture['frames'])
        results[folder.name] = result
        print(folder.name,json.dumps({k:v for k,v in result.items() if k not in ('action_chunks_native','frames','violating_frames')}),flush=True)
    report = dict(checkpoint=str(a.checkpoint),variant=pack['variant'],captures=results,
                  scope='Previous saved real observations; no action labels, no execution, no task-success estimate. These inputs were used in boundary fitting when present in the checkpoint training scope; not held-out validation. All timing-valid inputs, including dark ones, remain in the raw diagnostic count; image-quality failures are reported separately and would not authorize execution.',
                  latency_scope='Pre-resized RGB CNN+policy+output transfer; excludes PNG decode/cameras/serial/robot.',
                  robot_commands_sent=False,execution_authorized=False)
    a.output.write_text(json.dumps(report,indent=2))
    if a.export_inputs:
        torch.save(dict(captures=inputs,has_action_labels=False,execution_authorized=False),a.export_inputs)


if __name__=='__main__':
    main()
