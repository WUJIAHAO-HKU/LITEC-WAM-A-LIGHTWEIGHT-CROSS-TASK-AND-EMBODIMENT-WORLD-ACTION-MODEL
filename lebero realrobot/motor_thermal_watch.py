"""Read-only cooling monitor. Never enables torque, writes registers or moves.

Closes the serial port between readings. Refuses to continue if another control
session has enabled any motor. Readings are saved separately from task rollouts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from datetime import datetime


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threshold',type=int,default=48)
    parser.add_argument('--interval',type=float,default=30)
    parser.add_argument('--checks',type=int,default=40)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 35 <= args.threshold <= 50 or not 5 <= args.interval <= 60 or not 1 <= args.checks <= 120:
        raise ValueError('Invalid monitor settings')
    from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
    from safe_relative_joint import assert_unchanged_ports,JOINTS
    cfg=json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    consecutive=0
    with args.output.open('x',encoding='utf-8') as log:
        for check in range(args.checks):
            report={'time':datetime.now().astimezone().isoformat(),'check':check,'motors':{}}
            for side in ('left','right'):
                assert_unchanged_ports(cfg,side)
                robot=SO101Follower(SO101FollowerConfig(port=cfg[f'follower_{side}'],
                      id=f"{cfg['follower_id']}_{side}",cameras={}))
                bus=robot.bus
                try:
                    bus.connect()
                    for joint in JOINTS:
                        torque=int(bus.read('Torque_Enable',joint,normalize=False))
                        if torque != 0:
                            raise RuntimeError(f'{side}/{joint} is active; cooling monitor exits')
                        temperature=int(bus.read('Present_Temperature',joint,normalize=False))
                        status=int(bus.read('Status',joint,normalize=False))
                        if status != 0:
                            raise RuntimeError(f'{side}/{joint} status {status}')
                        report['motors'][f'{side}/{joint}']=temperature
                finally:
                    if bus.is_connected:
                        bus.disconnect(disable_torque=False)
            report['maximum']=max(report['motors'].values())
            consecutive=consecutive+1 if report['maximum'] <= args.threshold else 0
            report['ready']=consecutive >= 2
            line=json.dumps(report)
            log.write(line+'\n'); log.flush()
            print(line,flush=True)
            if report['ready']:
                return
            if check+1 < args.checks:
                time.sleep(args.interval)
    raise SystemExit('Cooling threshold not reached; no motion was issued')


if __name__ == '__main__': main()
