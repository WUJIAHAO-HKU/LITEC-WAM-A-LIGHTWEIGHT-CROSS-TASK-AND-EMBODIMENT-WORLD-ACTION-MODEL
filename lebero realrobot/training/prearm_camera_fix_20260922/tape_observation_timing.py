"""Validate live camera/state timing without opening any hardware.

Times are local host receipts, not sensor exposure timestamps. Passing this
check alone does not establish camera identity, collision freedom or task success.
"""
import math
import time


def refresh_captures_at_anchor(captures, retained, anchor):
    """Use the newest real packet at/before the measured state, never retime it.

    Frames can arrive while the serial state is being read. Keep recording,
    feature preparation and the live deadline on the same packet selection.
    """
    selected = dict(captures)
    for role, original in captures.items():
        for frame in retained.get(role, []):
            if (original.sequence < frame.sequence and
                    original.captured_monotonic <= frame.captured_monotonic <= anchor and
                    frame.sequence > selected[role].sequence):
                selected[role] = frame
    validate_action_freshness([dict(host_sample_monotonic=anchor, camera={
        r:dict(received_monotonic=f.captured_monotonic) for r,f in selected.items()})], anchor)
    return selected


class DeliveryMissCounter:
    """Count failed delivery cycles, not recoverable cache replacements."""
    def __init__(self):
        self.count = 0
        self.last_frame = None

    def missed(self, frame):
        if frame != self.last_frame:
            self.count += 1
            self.last_frame = frame
        return self.count

    def delivered(self):
        self.count = 0
        self.last_frame = None


def validate_action_freshness(observations, now, *, max_age=.15):
    """Check again AFTER inference, including oldest view receipt in latest sample.

    Passing a pre-inference input check does not authorize a late output. This
    guard must also run immediately before any future actuator write.
    """
    if not observations or not math.isfinite(now):
        raise ValueError('Missing observations or invalid current time')
    latest = observations[-1]
    if set(latest['camera']) != {'global', 'wrist'}:
        raise ValueError('Both physical views are required')
    stamps = [float(latest['host_sample_monotonic'])]
    stamps += [float(latest['camera'][role]['received_monotonic']) for role in ('global', 'wrist')]
    ages = [now-stamp for stamp in stamps]
    if not all(math.isfinite(age) and 0 <= age <= max_age for age in ages):
        raise ValueError(f'Prediction too old for execution: ages={ages}; limit={max_age}')
    return {'oldest_input_age_s': max(ages), 'execution_age_limit_s': max_age}


def wait_for_sample(start,index,period=.094,*,clock=time.monotonic,sleep=time.sleep):
    """Absolute schedule: time spent reading/encoding is not added to the period."""
    target=start+index*period
    remaining=target-clock()
    if remaining>0:sleep(remaining)
    return target


def wait_for_new_camera_pair(cameras,last_sequences,check_stop,*,max_wait=.07,
                             admission_age=.035,clock=time.monotonic,sleep=time.sleep):
    """Bounded wait for genuinely newer frames with processing-time headroom.

    Never reuse/retimestamp a repeated frame. Stale streams still fail at the
    unchanged 150ms ceiling. Reserve 60ms for pair delivery and approximately
    55ms for inference/readback: latest receipt admission is at most 35ms old.
    This is stricter input selection, not permission to execute an older plan.
    """
    start=clock()
    extended=False
    while True:
        check_stop()
        frames={role:camera.snapshot() for role,camera in cameras.items()}
        now=clock();ages={r:now-f.captured_monotonic for r,f in frames.items()}
        if any(not math.isfinite(age) or age<0 or age>.15 for age in ages.values()):
            raise RuntimeError('Camera input stale before inference: '+str(ages))
        if any(f.sequence<last_sequences[r] for r,f in frames.items()):
            raise RuntimeError('Camera sequence reversed')
        if all(f.sequence>last_sequences[r] for r,f in frames.items()) and max(ages.values())<=admission_age:
            return frames,{'wait_seconds':now-start,'admission_ages_s':ages,
                           'wait_extended_for_async_streams':extended}
        if now-start>=max_wait and not extended:
            # Only allow one extra capture-period wait when BOTH streams have
            # actually advanced since the last accepted pair. A repeated or
            # stale stream still fails. Never execute during this wait, and
            # keep the same 35ms admission / 150ms hard freshness limits.
            if all(f.sequence>last_sequences[r] for r,f in frames.items()):
                extended=True
            else:
                raise RuntimeError('No new sufficiently fresh camera pair within bounded wait; '
                                   f'ages={ages}; sequences='+str({r:f.sequence for r,f in frames.items()}))
        if extended and now-start>=2*max_wait:
            raise RuntimeError('No new sufficiently fresh camera pair within bounded wait after one async-stream retry; '
                               f'ages={ages}; sequences='+str({r:f.sequence for r,f in frames.items()}))
        sleep(.002)


def wait_for_prearm_camera_pair(cameras, last_sequences, check_stop, *,
                               deadline, armed, torque_enable_attempted,
                               clock=time.monotonic, sleep=time.sleep):
    """Allow a capture-period wait only before torque has ever been enabled.

    Startup consumes a single absolute history deadline, not a renewed timeout
    per pair. The existing 35ms admission and 150ms stale-frame checks remain
    unchanged. No frame is reused or retimestamped, and no hardware is written.
    """
    if armed or torque_enable_attempted:
        raise RuntimeError('Startup camera wait requires no torque enable attempt')
    if not math.isfinite(deadline):
        raise ValueError('Invalid startup camera deadline')

    def bounded_stop_check():
        check_stop()
        if clock() >= deadline:
            raise RuntimeError('Startup camera/history deadline reached; no torque enabled')

    frames, report = wait_for_new_camera_pair(
        cameras, last_sequences, bounded_stop_check, max_wait=.14,
        clock=clock, sleep=sleep)
    bounded_stop_check()
    return frames, {**report, 'mode': 'prearm_only',
                    'initial_wait_budget_s': .14, 'startup_deadline': deadline}


def validate_live_history(observations,now,*,period=.094,interval_tolerance=.025,max_camera_age=.15,max_view_skew=.10):
    if len(observations)!=5 or not math.isfinite(now):
        raise ValueError('Exactly five timestamped live observations required')
    times=[];sequences={role:[] for role in ('global','wrist')};ages=[];skews=[]
    for obs in observations:
        sampled=float(obs['host_sample_monotonic'])
        if not math.isfinite(sampled):raise ValueError('Nonfinite observation time')
        camera=obs['camera']
        if set(camera)!=set(sequences):raise ValueError('Physical global/wrist views required')
        received=[]
        for role in sequences:
            entry=camera[role]
            when=float(entry['received_monotonic'])
            if not math.isfinite(when):raise ValueError('Nonfinite frame receipt')
            age=sampled-when
            if not 0<=age<=max_camera_age:raise ValueError('Camera/state synchronization outside tolerance')
            sequence=entry['sequence']
            if not isinstance(sequence,int) or sequence<0:raise ValueError('Invalid camera sequence')
            sequences[role].append(sequence);ages.append(age);received.append(when)
        skew=abs(received[0]-received[1]);skews.append(skew)
        if skew>max_view_skew:raise ValueError('Global/wrist frame skew exceeds tolerance')
        times.append(sampled)
    intervals=[b-a for a,b in zip(times,times[1:])]
    if any(abs(x-period)>interval_tolerance for x in intervals):
        raise ValueError(f'Live history cadence differs from training: {intervals}')
    if any(any(b<=a for a,b in zip(ids,ids[1:])) for ids in sequences.values()):
        raise ValueError('Repeated/reversed camera sequence')
    age=now-times[-1]
    if not 0<=age<=max_camera_age:raise ValueError('Latest observation is stale')
    return {'history_intervals_s':intervals,'largest_camera_receipt_to_state_s':max(ages),
        'largest_view_skew_s':max(skews),'latest_observation_age_s':age,
        'timestamp_basis':'host_receipt_not_sensor_exposure','target_period_s':period}
