"""Bounded bimanual dispatch; no hardware access at import time.

Headroom is conservative admission, NOT a hard real-time guarantee. Unexpected
host/USB delay after a write remains fatal. Never finish a stale partial plan.
"""
import math
import time
from direct_goal_execution import validate_side_goals, write_side_goals
from tape_verified_stop import SIDES

PAIR_RESERVE_S=.060
SIDE_RESERVE_S=.030


def observation_deadline(observations, max_age=.15):
    latest=observations[-1]
    stamps=[float(latest['host_sample_monotonic'])]
    stamps += [float(latest['camera'][r]['received_monotonic']) for r in ('global','wrist')]
    if not all(math.isfinite(t) for t in stamps):raise ValueError('Invalid receipt time')
    return min(stamps)+max_age


def dispatch_pair(buses,goals,*,deadline,check,events,frame,contact,clock=time.monotonic):
    """Return False before ANY write if headroom is insufficient.

    events is a caller-owned in-memory list. No file I/O between writes; partial
    attempts are retained even on exceptions. Callers must stop on exceptions.
    """
    if set(buses)!=set(SIDES) or set(goals)!=set(SIDES) or not math.isfinite(deadline):
        raise ValueError('Invalid bimanual delivery')
    checked={s:validate_side_goals(goals[s]) for s in SIDES}
    started=False
    for side in SIDES:
        check()
        now=clock()
        remaining=deadline-now
        required=SIDE_RESERVE_S if started else PAIR_RESERVE_S
        if remaining < required:
            if started:raise RuntimeError('Bimanual delivery lost timing headroom after first write; stop required')
            events.append(dict(event='delivery_deferred_no_writes',frame=frame,
                               remaining_seconds=remaining,required_seconds=required))
            return False
        events.append(dict(event='command_attempt',side=side,frame=frame,goal=checked[side],
                           contact=contact[side],write_started_monotonic=now))
        started=True
        try:write_side_goals(buses[side],checked[side])
        except BaseException as exc:
            events.append(dict(event='command_write_failed',side=side,frame=frame,error=str(exc),
                               physical_delivery_unknown=True))
            raise
        completed=clock()
        events.append(dict(event='command_transmitted',side=side,frame=frame,
                           write_started_monotonic=now,write_completed_monotonic=completed,
                           host_write_duration_s=completed-now,
                           delivery_semantics='SDK write returned, not physical completion'))
        if not math.isfinite(completed) or completed<now or completed>deadline:
            raise RuntimeError('Motor write exceeded action deadline; stop required')
    return True
