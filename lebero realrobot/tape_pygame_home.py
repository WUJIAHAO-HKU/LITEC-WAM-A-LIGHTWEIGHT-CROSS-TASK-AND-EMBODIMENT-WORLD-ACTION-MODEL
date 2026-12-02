"""Run the existing pygame return-home interpolation with verified shutdown.

No learned action is used for homing. No saved pose is changed. Default dry.
"""
import argparse
import ctypes
import json
import time
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
from pygame_bimanual_recorder import RecorderController
from bimanual_recording import CameraWorker,validate_pose
from safe_relative_joint import assert_unchanged_ports,check_bus
from tape_closed_loop_trial import read_pose,temperatures,arm_seeded,check_servo_health
from tape_camera_binding import load_camera_binding,check_camera_warmup,verify_camera_binding
from tape_model_control import StopWatchdog
from tape_verified_stop import SIDES,JOINTS,close_followers
from task_thermal_preflight import check_start_temperatures
from direct_goal_execution import write_bimanual_goals
from tape_async_recorder import DualRecorder
from tape_interrupt_stop import DeferredInterruptStop


def pose_dict(q):return {s:dict(zip(JOINTS,q[k*6:(k+1)*6])) for k,s in enumerate(SIDES)}
def pose_array(q):return np.array([q[s][j] for s in SIDES for j in JOINTS])


def main(*, interrupts=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.execute:
        from robot_motion_interlock import assert_motion_allowed
        assert_motion_allowed()
    args.output.mkdir(exist_ok=False)
    config=json.loads(Path('config.json').read_text())
    target=validate_pose(json.loads(Path('initial_pose.json').read_text())['pose'])
    profile=json.loads(Path('probe_output/teleop_direct_execution_profile_20260921.json').read_text())
    gap=np.array(profile['goal_gap_limit']);gap[[5,11]]=3.
    cameras={};buses={};watch=None;recorder=None;failure=None;report={};trace=[]
    try:
        for side in SIDES:
            if interrupts:interrupts.check()
            assert_unchanged_ports(config,side)
            follower=SO101Follower(SO101FollowerConfig(port=config['follower_'+side],
                id=config['follower_id']+'_'+side,cameras={}))
            buses[side]=follower.bus;follower.bus.connect();check_bus(follower.bus,side)
        check_start_temperatures(temperatures(buses),{
            s:b.sync_read('Max_Temperature_Limit',normalize=False,num_retry=0) for s,b in buses.items()})
        initial=read_pose(buses)
        report.update(initial=initial.tolist(),target=target,execute_requested=args.execute,
            implementation='RecorderController.return_home + RecorderController._tick_home',home_speed=8.)
        binding=load_camera_binding(Path('probe_output/current_camera_identity_20260921_b/verified_binding.json'))
        for role,spec in binding.items():
            cam=CameraWorker(spec['index'],640,480,15,backend=cv2.CAP_DSHOW,reconnect=False)
            cameras[role]=cam;cam.start()
        until=time.monotonic()+12
        while True:
            if interrupts:interrupts.check()
            try:check_camera_warmup(cameras);break
            except RuntimeError:
                if time.monotonic()>until:raise
                time.sleep(.03)
        verify_camera_binding(binding)
        for role,cam in cameras.items():cv2.imwrite(str(args.output/(role+'_before.png')),cam.snapshot().frame)
        if args.execute:
            watch=StopWatchdog(buses,key_pressed=lambda:(bool(ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000)
                or (args.output/'STOP').exists() or bool(interrupts and interrupts.requested)),
                stop_reason='Operator requested stop (ESC / Ctrl+C / STOP file)')
            watch.thread.start();recorder=DualRecorder(args.output);last=initial.copy();frame=0;stall={}
            def arm():
                with watch.lock:
                    watch.check();q=read_pose(buses)
                    if np.max(abs(q-initial))>.5:raise RuntimeError('Pose moved during preflight')
                    arm_seeded(buses,q,int(config['follower_gripper_torque_limit']),watch)
                    return pose_dict(q)
            def write(goals):
                nonlocal last
                check_camera_warmup(cameras)
                desired=pose_array(validate_pose(goals))
                with watch.lock:
                    watch.check();q=read_pose(buses,True);now=time.monotonic()
                    if np.any(abs(last-q)>gap):raise RuntimeError('Homing tracking gap exceeds demonstrated admission')
                    if np.max(abs(desired-last))>3.:raise RuntimeError('Homing scheduling jump')
                    for i in range(12):
                        error=last[i]-q[i];old=stall.get(i)
                        if abs(error)<=3:stall.pop(i,None)
                        elif old is None or abs(q[i]-old[1])>.25 or np.sign(error)!=old[2]:
                            stall[i]=(now,q[i],np.sign(error))
                        elif now-old[0]>1.5:raise RuntimeError(f'Homing joint stalled: {i}')
                    write_bimanual_goals(buses,goals);last=desired
                    trace.append(dict(t=now,pose=q.tolist(),goal=last.tolist()));watch.pulse()
            controller=RecorderController.__new__(RecorderController)
            controller.hardware=SimpleNamespace(connected=True,arm_followers=arm,write_goals=write)
            controller.initial_pose=target;controller.state='就绪';controller.home_speed=8.;controller.pending=None
            def fail(exc):raise exc
            controller._fail=fail
            controller.return_home()
            print(controller.status,flush=True);deadline=time.monotonic()+35
            while controller.state=='回初始位':
                if time.monotonic()>deadline:raise RuntimeError('Homing deadline exceeded')
                with watch.lock:
                    watch.check();check_servo_health(buses,True,JOINTS[frame%5])
                    if any(t>=55 for vs in temperatures(buses).values() for t in vs.values()):raise RuntimeError('Thermal cutoff')
                controller._tick_home(time.monotonic())
                recorder.submit(frame,{r:c.snapshot().frame for r,c in cameras.items()});frame+=1
                time.sleep(.094)
            # Observe the measured final pose; GUI's elapsed interpolation alone
            # is NOT proof that the actuators reached their target.
            for _ in range(8):
                write(target);recorder.submit(frame,{r:c.snapshot().frame for r,c in cameras.items()});frame+=1
                time.sleep(.094)
            with watch.lock:final=read_pose(buses,True)
            report.update(final=final.tolist(),max_final_error=float(np.max(abs(final-pose_array(target)))))
            if report['max_final_error']>3.:raise RuntimeError('Saved initial pose not reached within three native units')
            report['returned_home_verified']=True
    except BaseException as exc:failure=f'{type(exc).__name__}: {exc}'
    finally:
        if watch:
            try:watch.finish()
            except Exception as exc:failure=failure or str(exc)
        try:report['shutdown']=close_followers(buses,torque_enable_attempted=bool(watch and watch.enable_attempted))
        except Exception as exc:
            report['shutdown_error']=str(exc);failure=failure or str(exc)
            from robot_motion_interlock import latch_stop_failure
            try:latch_stop_failure(getattr(exc,'report',{'error':str(exc)}))
            except Exception as latch_error:
                report['interlock_write_error']=str(latch_error)
                print('STOP NOT VERIFIED; DO NOT RESTART. USE PHYSICAL POWER STOP.',flush=True)
        for c in cameras.values():c.stop()
        if recorder:
            try:report['recording']=recorder.close()
            except Exception as exc:failure=failure or str(exc)
        report.update(failure=failure,trace=trace)
        (args.output/'result.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k not in ('trace','shutdown')},indent=2),flush=True)
    if failure:raise SystemExit(1)


if __name__=='__main__':
    with DeferredInterruptStop() as interrupts:
        main(interrupts=interrupts)
