"""Wait for GPU headroom and start one offline precision fit; no other jobs are stopped."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'tape_precision_20260919_v1'
STATUS = ROOT/'tape_precision_launch_status.json'


def status(value):
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(STATUS)


def main():
    if RUN.exists():
        raise FileExistsError(RUN)
    deadline = time.monotonic()+6*3600
    while True:
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True).splitlines()[0])
        disk = shutil.disk_usage(ROOT).free
        if free >= 4500 and disk >= 8*1024**3:
            break
        status({'state': 'waiting_for_resources', 'gpu_free_mib': free,
            'required_gpu_free_mib': 4500, 'disk_free_gib': disk/1024**3,
            'timestamp_unix': time.time(), 'robot_commands_sent': False,
            'other_processes_modified': False})
        if time.monotonic() >= deadline:
            status({'state': 'resource_wait_expired', 'robot_commands_sent': False})
            raise TimeoutError('Resource wait expired after six hours; other projects untouched')
        time.sleep(30)
    command = [sys.executable, str(ROOT/'train_tape_precision.py'),
        '--cache', str(ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'),
        '--resume', str(ROOT/'tape_fixed_scene_convergence_20260919_v1/best.pt'),
        '--warm-start', '--output', str(RUN), '--steps', '60000', '--batch', '128',
        '--lr', '0.000003', '--eval-every', '1000', '--save-every', '500',
        '--min-steps', '12000', '--patience', '4']
    with (ROOT/'tape_precision_20260919_v1.log').open('x') as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL)
        status({'state': 'training', 'pid': proc.pid, 'run': str(RUN),
            'timestamp_unix': time.time(), 'robot_commands_sent': False})
        code = proc.wait()
    status({'state': 'training_ended' if code == 0 else 'training_failed',
        'returncode': code, 'run': str(RUN), 'timestamp_unix': time.time(),
        'robot_commands_sent': False})
    if code:
        raise RuntimeError('Training failed; existing checkpoints preserved, no automatic restart')


if __name__ == '__main__':
    main()
