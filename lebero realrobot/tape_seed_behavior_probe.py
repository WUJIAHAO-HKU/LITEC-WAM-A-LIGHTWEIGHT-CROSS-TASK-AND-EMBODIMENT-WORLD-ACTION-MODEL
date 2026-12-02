"""Supervised CURRENT-position seed test; always verified torque-off afterward.

Tests one left wrist-roll joint, no displacement requested, no model execution.
Does not assume position writes preserve disabled torque on this servo firmware.
"""
import json
from pathlib import Path
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from safe_relative_joint import assert_unchanged_ports, check_bus
from tape_verified_stop import close_followers


def main():
    config=json.loads(Path('config.json').read_text())
    output=Path('probe_output/tape_seed_behavior_v1.json')
    if output.exists(): raise FileExistsError(output)
    buses={}; owners=[]; touched=False
    report={'scope':'Current-position single-joint seed diagnostic; not a model trial'}
    try:
        for side in ('left','right'):
            assert_unchanged_ports(config,side)
            robot=SO101Follower(SO101FollowerConfig(port=config['follower_'+side],
                id=config['follower_id']+'_'+side,cameras={}))
            owners.append(robot); buses[side]=robot.bus; robot.bus.connect()
            check_bus(robot.bus,side)
        bus=buses['left']; joint='wrist_roll'
        q=bus.read('Present_Position',joint,normalize=False,num_retry=0)
        report['before']={register:bus.read(register,joint,normalize=False,num_retry=0)
            for register in ('Present_Position','Goal_Position','Torque_Enable')}
        touched=True
        bus.write('Goal_Position',joint,q,normalize=False,num_retry=0)
        report['after']={register:bus.read(register,joint,normalize=False,num_retry=0)
            for register in ('Present_Position','Goal_Position','Torque_Enable')}
    except Exception as exc:
        report['error']=str(exc)
        raise
    finally:
        try: report['shutdown']=close_followers(buses,torque_enable_attempted=touched)
        except Exception as exc:
            report['shutdown']=getattr(exc,'report',{})
            report['stop_error']=str(exc)
            print('PHYSICAL POWER STOP REQUIRED',flush=True)
            raise
        finally:
            output.write_text(json.dumps(report,indent=2))
            print(json.dumps(report),flush=True)


if __name__=='__main__': main()
