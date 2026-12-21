"""Shared absolute normalized goal transport; no arming or hidden rescaling.

Teleoperation and policy control supply goals in the SAME motor coordinates.
Callers own startup, contact handling, temporal checks, health checks and stop.
"""
import math
from tape_verified_stop import JOINTS, SIDES


def validate_side_goals(goals):
    if set(goals) != set(JOINTS):
        raise ValueError('Need all six joint goals')
    result={}
    for joint in JOINTS:
        value=float(goals[joint])
        low=0. if joint=='gripper' else -100.
        if not math.isfinite(value) or not low<=value<=100.:
            raise ValueError(f'Invalid normalized goal for {joint}: {value}')
        result[joint]=value
    return result


def write_side_goals(bus, goals):
    bus.sync_write('Goal_Position',validate_side_goals(goals),num_retry=0)


def write_bimanual_goals(buses, goals):
    if set(buses)!=set(SIDES) or set(goals)!=set(SIDES):
        raise ValueError('Both arms required')
    # Validate the entire action before either side can move.
    checked={side:validate_side_goals(goals[side]) for side in SIDES}
    for side in SIDES:write_side_goals(buses[side],checked[side])
