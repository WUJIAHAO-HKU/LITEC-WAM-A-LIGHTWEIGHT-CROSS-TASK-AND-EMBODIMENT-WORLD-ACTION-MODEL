"""Causal fixed-time history selection. Pure Python; never opens robot I/O.

Receipts are host timestamps, NOT exposure timestamps. Held frames retain their
original sequence and receipt; nothing is interpolated or relabelled as fresh.
The existing controller is deliberately not wired to this candidate interface.
"""
import bisect
import math

PERIOD = .094
CONTEXT = 5


class HistoricalContextNotReady(ValueError):
    """A past context slot is missing; not permission to relax live freshness."""


def _validate(stream, camera=False):
    if not stream:
        raise ValueError('Empty observation stream')
    stamps = [float(x['time']) for x in stream]
    if any(not math.isfinite(x) for x in stamps):
        raise ValueError('Nonfinite timestamp')
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Receipts must strictly increase; deduplicate before alignment')
    if camera:
        seq = [x['sequence'] for x in stream]
        if any(not isinstance(x, int) or x < 0 for x in seq):
            raise ValueError('Invalid camera sequence')
        if any(b <= a for a, b in zip(seq, seq[1:])):
            raise ValueError('Camera sequences must strictly increase')
    return stamps


def align_history(cameras, states, anchor, now, *, period=PERIOD,
                  max_history_age=.20, max_state_age=.12,
                  max_latest_age=.15, max_view_skew=.10):
    """Return indices + explicit timing for five causal slots and current state.

Timing columns: global age/repeat/source-gap, wrist age/repeat/source-gap,
state age. Ages and gaps are normalized by the training period. A source gap
is relative to the previous SELECTED receipt (zero for repeats/first slot).
Latest input freshness and view skew are unchanged from the existing guard.
"""
    if set(cameras) != {'global', 'wrist'}:
        raise ValueError('Both physical camera streams required')
    values = (anchor, now, period, max_history_age, max_state_age, max_latest_age, max_view_skew)
    if not all(math.isfinite(x) for x in values) or period <= 0:
        raise ValueError('Invalid time configuration')
    if min(values[3:]) <= 0 or now < anchor or now-anchor > max_latest_age:
        raise ValueError('Stale or future anchor')
    stamps = {role: _validate(stream, True) for role, stream in cameras.items()}
    state_stamps = _validate(states)
    grid = [anchor+(i-CONTEXT+1)*period for i in range(CONTEXT)]
    chosen = {role: [] for role in cameras}
    state_ids, timing = [], []
    for target in grid:
        row, received = [], []
        indices={r:bisect.bisect_right(stamps[r],target+1e-9)-1 for r in cameras}
        if min(indices.values())<0:
            raise HistoricalContextNotReady('Insufficient causal camera history')
        oldest=min(stamps[r][indices[r]] for r in cameras)
        # Synchronize a fast view using a real buffered older packet, not a
        # fabricated timestamp, when the newest packet is too far ahead.
        for r in cameras:
            indices[r]=bisect.bisect_right(stamps[r],min(target,oldest+max_view_skew)+1e-9)-1
        for role in ('global', 'wrist'):
            index = indices[role]
            if index < 0:
                raise HistoricalContextNotReady('Insufficient causal camera history')
            receipt = stamps[role][index]
            age = max(0., target-receipt)
            if age > max_history_age:
                raise HistoricalContextNotReady('Historical camera gap exceeds supported range')
            previous = chosen[role][-1] if chosen[role] else None
            repeat = previous == index
            gap = receipt-stamps[role][previous] if previous is not None else 0.
            row.extend((age/period, float(repeat), gap/period))
            chosen[role].append(index)
            received.append(receipt)
        if abs(received[0]-received[1]) > max_view_skew+1e-9:
            raise ValueError('Camera view skew exceeds unchanged tolerance')
        si = bisect.bisect_right(state_stamps, target+1e-9)-1
        if si < 0 or target-state_stamps[si] > max_state_age:
            raise HistoricalContextNotReady('Missing fresh causal joint observation')
        state_ids.append(si)
        row.append(max(0., target-state_stamps[si])/period)
        timing.append(row)
    newest = [states[state_ids[-1]]['time']]
    newest += [cameras[r][chosen[r][-1]]['time'] for r in cameras]
    if any(not 0 <= now-stamp <= max_latest_age for stamp in newest):
        raise ValueError('Latest input stale; repeated frames do not refresh age')
    return dict(grid=grid, camera_indices=chosen, state_indices=state_ids,
                timing=timing, action_anchor=anchor, action_period_s=period,
                oldest_latest_input_age_s=max(now-x for x in newest),
                timestamp_basis='host_receipt_not_exposure', execution_authorized=False)


class TimestampHistoryBuffer:
    """Bounded independent streams; payloads may be RGB arrays or feature IDs."""
    def __init__(self, max_records=128):
        if max_records < 8:
            raise ValueError('Buffer too small')
        self.max_records = max_records
        self.cameras = {'global': [], 'wrist': []}
        self.states = []

    def add_camera(self, role, sequence, receipt, payload):
        if role not in self.cameras or not isinstance(sequence, int) or sequence < 0 or not math.isfinite(receipt):
            raise ValueError('Invalid camera packet')
        stream = self.cameras[role]
        if stream and sequence == stream[-1]['sequence']:
            if receipt != stream[-1]['time']:
                raise ValueError('Repeated frame cannot acquire a new timestamp')
            return False
        if stream and (sequence < stream[-1]['sequence'] or receipt <= stream[-1]['time']):
            raise ValueError('Reversed camera packet')
        stream.append(dict(sequence=sequence, time=float(receipt), payload=payload))
        del stream[:-self.max_records]
        return True

    def add_state(self, receipt, payload):
        if not math.isfinite(receipt) or (self.states and receipt <= self.states[-1]['time']):
            raise ValueError('Invalid/reversed state timestamp')
        self.states.append(dict(time=float(receipt), payload=payload))
        del self.states[:-self.max_records]

    def aligned(self, now):
        if not self.states:
            raise ValueError('Missing state')
        return align_history(self.cameras, self.states, self.states[-1]['time'], now)
