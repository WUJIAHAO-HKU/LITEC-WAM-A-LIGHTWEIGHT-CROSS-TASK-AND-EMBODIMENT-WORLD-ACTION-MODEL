"""Bounded read-only startup history gate, not an armed recovery mechanism."""
import math
from tape_observation_timing import validate_action_freshness
from tape_time_alignment import HistoricalContextNotReady


class PrearmHistoryGate:
    def __init__(self, started, timeout=3.):
        if not math.isfinite(started) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Invalid startup history deadline')
        self.started, self.timeout = started, timeout
        self.complete = False
        self.waits = 0

    def check(self, buffer, now, *, armed):
        if armed:
            raise RuntimeError('Pre-arm history wait cannot be used with torque enabled')
        if not math.isfinite(now) or now < self.started:
            raise ValueError('Invalid startup history clock')
        if self.complete:
            return dict(ready=True, waits=self.waits, elapsed_s=now-self.started)
        if now-self.started >= self.timeout:
            raise RuntimeError('Startup history did not become valid within 3 seconds; no torque enabled')
        if not buffer.states:
            raise ValueError('Missing latest measured state')
        anchor = buffer.states[-1]['time']
        # Old/missing LIVE inputs are never converted into a startup retry.
        # Only historical gaps may wait for a genuinely new rolling window.
        latest = {}
        for role in ('global', 'wrist'):
            causal = [p for p in buffer.cameras[role] if p['time'] <= anchor]
            if not causal:
                raise ValueError('Missing latest causal camera packet')
            latest[role] = dict(received_monotonic=causal[-1]['time'])
        validate_action_freshness([dict(host_sample_monotonic=anchor,camera=latest)], now)
        try:
            plan = buffer.aligned(now)
        except HistoricalContextNotReady as exc:
            self.waits += 1
            return dict(ready=False, reason=str(exc), waits=self.waits,
                        elapsed_s=now-self.started, torque_enable_attempted=False)
        self.complete = True
        return dict(ready=True, waits=self.waits, elapsed_s=now-self.started,
                    grid=plan['grid'], timing=plan['timing'])
