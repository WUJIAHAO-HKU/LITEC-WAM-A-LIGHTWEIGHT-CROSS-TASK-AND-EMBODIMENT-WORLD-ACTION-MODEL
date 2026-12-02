"""Bounded single body-joint response measurement; NOT model/task execution.

Default is read-only. No torque/PID/EEPROM tuning. The selected body joint
moves at most 3 native units; all other motors must remain unpowered.
Default demand is 1.5; 3 is an explicit diagnostic ceiling, not a task limit.
"""
import argparse
import ctypes
import json
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from bimanual_recording import CameraWorker
from safe_relative_joint import assert_unchanged_ports, check_bus
from tape_camera_binding import load_camera_binding, check_camera_warmup, verify_camera_binding
from tape_closed_loop_trial import read_pose, temperatures
from tape_model_control import StopWatchdog
from tape_verified_stop import SIDES, JOINTS, close_followers
from task_thermal_preflight import check_start_temperatures


def fixed_target(start, delta, elapsed):
    if not np.isfinite([start, delta, elapsed]).all() or not 0 < abs(delta) <= 3.:
        raise ValueError('Finite nonzero delta <= 3 required')
    if not -100 <= start+delta <= 100 or elapsed < 0:
        raise ValueError('Target outside calibration or negative time')
    return float(start + np.sign(delta)*min(abs(delta), elapsed*2.))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side',choices=SIDES,default='left')
    parser.add_argument('--joint',choices=JOINTS[:5],default='shoulder_pan')
    parser.add_argument('--delta',type=float,default=1.5)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    fixed_target(0,args.delta,0)
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path('config.json').read_text())
    binding=load_camera_binding(Path('probe_output/current_camera_identity_20260921_b/verified_binding.json'))
    buses={};cameras={};watch=None;failure=None;report={};samples=[];initial=None
    joint=args.joint;selected=(0 if args.side=='left' else 6)+JOINTS.index(joint)
    try:
        for side in SIDES:
            assert_unchanged_ports(config,side)
            follower=SO101Follower(SO101FollowerConfig(port=config['follower_'+side],
                id=config['follower_id']+'_'+side,cameras={}))
            buses[side]=follower.bus;follower.bus.connect();check_bus(follower.bus,side)
        check_start_temperatures(temperatures(buses),{
            s:b.sync_read('Max_Temperature_Limit',normalize=False,num_retry=0) for s,b in buses.items()})
        initial=read_pose(buses);target=fixed_target(initial[selected],args.delta,2.)
        report.update(initial=initial.tolist(),side=args.side,joint=joint,target=target,
            execute_requested=args.execute,scope='single body joint only; <=3 native units')
        for role,spec in binding.items():
            camera=CameraWorker(spec['index'],640,480,15,backend=cv2.CAP_DSHOW,reconnect=False)
            cameras[role]=camera;camera.start()
        deadline=time.monotonic()+12
        while True:
            try:check_camera_warmup(cameras);break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                time.sleep(.02)
        verify_camera_binding(binding)
        for role,camera in cameras.items():cv2.imwrite(str(args.output/(role+'_before.png')),camera.snapshot().frame)
        if args.execute:
            watch=StopWatchdog(buses,key_pressed=lambda:bool(ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000) or Path('STOP').exists())
            watch.thread.start()
            bus=buses[args.side]
            with watch.lock:
                watch.check()
                q=read_pose(buses)
                if np.max(abs(q-initial))>.15:raise RuntimeError('Pose changed during preflight')
                watch.enable_attempted=True;watch.pulse()
                # Goal writes may energize this firmware, so the stop path is
                # armed before any write. Seed exactly the measured raw count.
                raw=bus.read('Present_Position',joint,normalize=False,num_retry=0)
                bus.write('Goal_Position',joint,raw,normalize=False,num_retry=0)
                if bus.read('Torque_Enable',joint,normalize=False,num_retry=0)==0:
                    bus.enable_torque(joint,num_retry=0)
                watch.pulse()
            begin=time.monotonic();last=None;frame_seq={};next_write=begin
            while time.monotonic()-begin<3.:
                watch.check();check_camera_warmup(cameras)
                with watch.lock:
                    watch.check();q=read_pose(buses,armed=None);elapsed=time.monotonic()-begin
                    for side,b in buses.items():
                        status=b.sync_read('Torque_Enable',normalize=False,num_retry=0)
                        if any(status[j]!=int(side==args.side and j==joint) for j in JOINTS):
                            raise RuntimeError('Unexpected torque state on selected or unselected joint')
                    if abs(q[selected]-initial[selected])>abs(args.delta)+.15:
                        raise RuntimeError('Selected joint exceeded measurement envelope')
                    if np.max(abs(np.delete(q-initial,selected)))>.5:
                        raise RuntimeError('Unselected joint moved')
                    if bus.read('Present_Temperature',joint,normalize=False,num_retry=0)>52:
                        raise RuntimeError('Thermal margin lost')
                    if time.monotonic()>=next_write:
                        goal=fixed_target(initial[selected],args.delta,elapsed)
                        if last is None or abs(goal-last)>1e-6:
                            # Timing stalls never create an oversized command jump.
                            previous=initial[selected] if last is None else last
                            goal=float(np.clip(goal,previous-.2,previous+.2))
                            bus.write('Goal_Position',joint,goal,num_retry=0);last=goal
                        next_write=time.monotonic()+.1
                    samples.append(dict(t=elapsed,pose=q.tolist(),requested=last,
                        goal_raw=bus.read('Goal_Position',joint,normalize=False,num_retry=0),
                        actual_raw=bus.read('Present_Position',joint,normalize=False,num_retry=0),
                        current_raw=bus.read('Present_Current',joint,normalize=False,num_retry=0)))
                    watch.pulse()
                for role,camera in cameras.items():
                    frame=camera.snapshot()
                    if frame.sequence!=frame_seq.get(role):
                        cv2.imwrite(str(args.output/f'{role}_{frame.sequence:06d}.jpg'),frame.frame)
                        frame_seq[role]=frame.sequence
                time.sleep(.02)
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}'
    finally:
        if watch:
            try:watch.finish()
            except Exception as exc:
                report['watchdog_error']=str(exc);failure=failure or str(exc)
        try:report['shutdown']=close_followers(buses,torque_enable_attempted=bool(watch and watch.enable_attempted))
        except Exception as exc:report['shutdown_error']=str(exc);failure=failure or str(exc)
        report['all_torque_off_verified']=report.get('shutdown',{}).get('all_torque_off_verified')
        for camera in cameras.values():camera.stop()
        report.update(failure=failure,samples=samples)
        if samples:
            actual=np.array([s['pose'][selected] for s in samples])
            raw_positions=[s['actual_raw'] for s in samples]
            count_span=max(raw_positions)-min(raw_positions)
            report.update(max_measured_displacement=float(np.max(abs(actual-initial[selected]))),
                          final_goal_error=float(samples[-1]['requested']-actual[-1]),
                          encoder_count_span=count_span,
                          response_verdict=('RESPONSE_OBSERVED_NOT_TASK_QUALIFIED' if count_span>3
                                            else 'NO_CLEAR_RESPONSE_REQUIRES_INSPECTION'))
        (args.output/'result.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k not in ('samples','shutdown')},indent=2),flush=True)
    if failure:raise SystemExit(1)


if __name__=='__main__':main()
