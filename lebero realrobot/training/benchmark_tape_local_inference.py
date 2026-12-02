"""Compare CPU inference against recorded SSH predictions; never opens robot I/O."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).with_name('local_runtime')))
from infer_tape_wam import TapeInPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--shadow', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    policy = TapeInPolicy(args.checkpoint, 'cpu')
    ready = json.loads((args.shadow/'model_ready.json').read_text())
    if (ready['checkpoint_step'] != policy.saved['step'] or
            ready['checkpoint'] != policy.saved.get('source_checkpoint')):
        raise ValueError('Local weights and reference SSH run have different provenance')
    policy.warmup()
    inputs = [json.loads(s) for s in (args.shadow/'input_samples.jsonl').read_text().splitlines()]
    replies = [json.loads(s) for s in (args.shadow/'shadow.jsonl').read_text().splitlines()]
    samples = []
    for item, reply in zip(inputs, replies, strict=True):
        views = []
        for role in ('global', 'wrist'):
            images = []
            for frame in item['frames']:
                image = cv2.imdecode(np.fromfile(args.shadow/role/f'{frame:06d}.png', dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError('Missing observed RGB frame')
                images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            views.append(images)
        samples.append((views, [o['native_state'] for o in item['observations']], reply['response']['actions']))
    results = []
    for threads in (1, 2, 4, 6):
        torch.set_num_threads(threads)
        policy.warmup()
        times = []; differences = []
        for i in range(12):
            views, states, reference = samples[i % len(samples)]
            start = time.perf_counter()
            prediction = policy.predict(*views, states)
            times.append(time.perf_counter()-start)
            differences.append(float(np.abs(prediction['actions']-np.asarray(reference)).max()))
        report = {'threads': threads, 'p50_ms': float(np.median(times)*1000),
                  'p95_ms': float(np.percentile(times, 95)*1000),
                  'max_ms': float(max(times)*1000),
                  'max_action_difference_vs_remote_native': max(differences)}
        results.append(report)
        print(json.dumps(report), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump({'checkpoint': str(args.checkpoint), 'step': policy.saved['step'],
                   'scope': 'Stored real images only; not live control or task success',
                   'motor_commands_sent': False, 'benchmarks': results}, out, indent=2)


if __name__ == '__main__':
    main()
