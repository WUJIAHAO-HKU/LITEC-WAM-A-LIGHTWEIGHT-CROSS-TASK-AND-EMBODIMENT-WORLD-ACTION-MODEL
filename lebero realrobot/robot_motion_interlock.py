"""Persistent restart block after unverified stop. Does not access hardware."""
import json
from pathlib import Path
import argparse

FAULT=Path(__file__).resolve().parent/'robot_motion_fault.json'


def assert_motion_allowed(path=FAULT):
    if Path(path).exists():
        raise RuntimeError('Motion blocked after unverified torque-off. Power off the followers. '
                           'Require on-site recovery and independent read-only torque verification before clearing the fault.')


def latch_stop_failure(report,path=FAULT):
    path=Path(path)
    # Never overwrite earlier fault evidence or auto-clear on another run.
    try:
        with path.open('x',encoding='utf-8') as f:
            json.dump(dict(motion_blocked=True,reason='unverified_stop',report=report),f,indent=2)
    except FileExistsError:pass


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args()
    assert_motion_allowed()
