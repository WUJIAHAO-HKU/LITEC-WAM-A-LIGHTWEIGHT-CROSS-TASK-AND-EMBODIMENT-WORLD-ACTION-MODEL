"""Verified follower shutdown helpers, with no import-time hardware access.

Software cannot guarantee a stop when power/USB/servo communications fail.
Failures are explicit and require the on-site operator's physical power stop.
This module never enables torque or silently suppresses stop failures.
"""
import math
import time

SIDES=('left','right')
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


class StopNotVerified(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__('Follower torque-off NOT verified. On-site operator must use the physical power stop.')


def disable_and_verify(buses,*,num_retry=1):
    """Attempt every available joint even if an earlier side/joint fails.

Writes are performed first for all joints, then read back for all joints, so
one failed acknowledgement does not postpone the other arm's stop attempt.
An acknowledgement failure remains an error even if read-back later says off.
"""
    report={'all_torque_off_verified':False,'joints':{},'physical_stop_required':False}
    for side in SIDES:
        bus=buses.get(side)
        for joint in JOINTS:
            entry={'disable_attempted':False,'torque_after':None,'errors':[],
                   'torque_readbacks':[],'additional_disable_attempts':0}
            report['joints'][side+'/'+joint]=entry
            if bus is None or not bus.is_connected:
                entry['errors'].append('Bus unavailable; torque state unknown')
                continue
            entry['disable_attempted']=True
            try:bus.disable_torque(joint,num_retry=num_retry)
            except Exception as exc:entry['errors'].append('Disable command: '+str(exc))
    for side in SIDES:
        bus=buses.get(side)
        if bus is None or not bus.is_connected:continue
        for joint in JOINTS:
            entry=report['joints'][side+'/'+joint]
            try:
                value=bus.read('Torque_Enable',joint,normalize=False,num_retry=num_retry)
                if not isinstance(value,(int,float)) or not math.isfinite(value):
                    raise ValueError('Invalid torque status')
                entry['torque_after']=value
                entry['torque_readbacks'].append(value)
                if value!=0:entry['errors'].append('Torque remains enabled or status invalid')
            except Exception as exc:entry['errors'].append('Read-back: '+str(exc))
    # At most two extra write/read rounds, only for unconfirmed joints. Do not
    # unlock EEPROM or send Goal_Position while stopping. Keep every original
    # error even if a later zero arrives: recovery does NOT authorize restart.
    for _ in range(2):
        pending=[(side,joint) for side in SIDES for joint in JOINTS
                 if report['joints'][side+'/'+joint]['torque_after']!=0]
        if not pending:break
        for side,joint in pending:
            bus=buses.get(side);entry=report['joints'][side+'/'+joint]
            if bus is None or not bus.is_connected:continue
            entry['additional_disable_attempts']+=1
            try:bus.write('Torque_Enable',joint,0,normalize=False,num_retry=0)
            except Exception as exc:entry['errors'].append('Repeat disable: '+str(exc))
        time.sleep(.02)
        for side,joint in pending:
            bus=buses.get(side);entry=report['joints'][side+'/'+joint]
            if bus is None or not bus.is_connected:continue
            try:
                value=bus.read('Torque_Enable',joint,normalize=False,num_retry=0)
                if not isinstance(value,(int,float)) or not math.isfinite(value):
                    raise ValueError('Invalid torque status')
                entry['torque_after']=value;entry['torque_readbacks'].append(value)
                if value!=0:entry['errors'].append('Torque still enabled after repeat disable')
            except Exception as exc:
                entry['torque_after']=None;entry['errors'].append('Repeat read-back: '+str(exc))
    # A second full read catches joints re-enabled while stopping the other arm.
    time.sleep(.02)
    for side in SIDES:
        bus=buses.get(side)
        if bus is None or not bus.is_connected:continue
        for joint in JOINTS:
            entry=report['joints'][side+'/'+joint]
            try:
                value=bus.read('Torque_Enable',joint,normalize=False,num_retry=0)
                if not isinstance(value,(int,float)) or not math.isfinite(value):
                    raise ValueError('Invalid torque status')
                entry['torque_after']=value;entry['torque_readbacks'].append(value)
                if value!=0:entry['errors'].append('Final stop confirmation failed')
            except Exception as exc:
                entry['torque_after']=None;entry['errors'].append('Final read-back: '+str(exc))
    ok=all(x['torque_after']==0 and not x['errors'] for x in report['joints'].values())
    report['all_torque_off_verified']=ok
    report['physical_stop_required']=not ok
    return report


def close_followers(buses,*,torque_enable_attempted):
    """Read-only sessions send no writes. Armed/partly armed sessions must verify stop.

Pass torque_enable_attempted=True BEFORE the first enable call, not only after
both arms have armed successfully. The returned report belongs in the run record.
"""
    report=(disable_and_verify(buses) if torque_enable_attempted else {
        'all_torque_off_verified':None,'physical_stop_required':False,
        'scope':'read-only session; no torque enable/disable attempted','joints':{}})
    report['disconnect_errors']=[]
    for side in SIDES:
        bus=buses.get(side)
        if bus is None or not bus.is_connected:continue
        try:bus.disconnect(disable_torque=False)
        except Exception as exc:report['disconnect_errors'].append(side+': '+str(exc))
    if torque_enable_attempted and not report['all_torque_off_verified']:
        raise StopNotVerified(report)
    if report['disconnect_errors']:
        error=RuntimeError('Follower disconnect errors: '+repr(report['disconnect_errors']))
        error.report=report
        raise error
    return report
