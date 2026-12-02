"""Serial training continuation only. Never starts cameras, evaluation, or robots."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT/'tape_fixed_scene_20260919_v1'
OUTPUT = ROOT/'tape_fixed_scene_convergence_20260919_v1'


def main():
    deadline = time.monotonic()+2*3600
    while not (PARENT/'completed.json').exists():
        process = Path('/proc/54974/cmdline')
        if not process.exists() or str(PARENT) not in process.read_bytes().decode().replace('\x00', ' '):
            raise RuntimeError('Parent training stopped unexpectedly; preserve results and inspect logs')
        if time.monotonic() > deadline:
            raise TimeoutError('Parent training wait expired')
        time.sleep(10)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    while True:
        if shutil.disk_usage(ROOT).free < 8*1024**3:
            raise RuntimeError('Insufficient disk reserve; no data deleted')
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True).splitlines()[0])
        if free >= 3500:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('GPU headroom wait expired; other projects left untouched')
        time.sleep(10)
    command = [sys.executable, str(ROOT/'train_tape_fixed_scene.py'),
        '--cache', str(ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'),
        '--resume', str(PARENT/'best.pt'), '--output', str(OUTPUT),
        '--steps', '120000', '--lr', '0.00001', '--until-plateau',
        '--min-steps', '24000', '--patience', '6', '--relative-improvement', '0.005']
    # There is deliberately no --saved-scene option and no deployment step.
    print('CONTINUE '+json.dumps({'command': command,
        'scope': 'Train on all three demos; fixed training-subset loss and action metrics only',
        'maximum_steps_is_not_convergence': True, 'robot_commands_sent': False}), flush=True)
    with (ROOT/'tape_fixed_scene_convergence_20260919_v1.log').open('x') as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL).returncode
    if code:
        raise RuntimeError(f'Continuation exited {code}; no automatic restart or deployment')
    print('TRAINING_ENDED '+(OUTPUT/'completed.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
