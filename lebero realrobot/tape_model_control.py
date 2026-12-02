"""Model-proposal guards for initial supervised closed-loop qualification.

No robot connection at import. Six-unit excursion is a SHORT-TRIAL envelope,
not a definition of task completion. Contact detection is not grasp detection.
"""
import threading
import time

import numpy as np

from contact_aware_gripper import ContactAwareGripper
from tape_observation_timing import validate_action_freshness
from tape_verified_stop import SIDES, JOINTS, disable_and_verify

LOW = np.array([-100.]*5+[0.]+[-100.]*5+[0.])
HIGH = np.full(12, 100.)


class ProposalGuard:
    def __init__(self, initial, gripper_config):
        self.initial = self.pose(initial)
        self.last = self.initial.copy()
        self.grippers = [ContactAwareGripper(**gripper_config) for _ in SIDES]

    @staticmethod
    def pose(value):
        value = np.asarray(value, dtype=float)
        if value.shape != (12,) or not np.isfinite(value).all():
            raise ValueError('Need finite 12-joint native pose')
        if np.any(value < LOW) or np.any(value > HIGH):
            raise ValueError('Pose outside calibrated normalized joint domain')
        return value.copy()

    def propose(self, chunk, measured, observations, now):
        validate_action_freshness(observations, now)
        q = self.pose(measured)
        chunk = np.asarray(chunk, dtype=float)
        if chunk.shape != (8, 12) or not np.isfinite(chunk).all():
            raise ValueError('Invalid model action chunk')
        if np.any(chunk < LOW) or np.any(chunk > HIGH):
            raise ValueError('Unbounded model output')
        if np.max(np.abs(q-self.initial)) > 6.:
            raise ValueError('Measured pose left initial short-trial envelope')
        if np.max(np.abs(chunk[0]-self.initial)) > 6.:
            raise ValueError('First model proposal left initial short-trial envelope')
        if np.max(np.abs(q-self.last)) > 3.:
            raise ValueError('Measured actuator tracking error exceeds 3 native units')
        requested = chunk[0].copy()
        contact = {}
        for side, index, clutch in zip(SIDES, (5, 11), self.grippers):
            decision = clutch.update(leader=requested[index], desired=requested[index], follower=q[index])
            requested[index] = decision.target
            contact[side] = {'event': decision.event, 'latched': clutch.latched,
                             'contact_adjusted_target': decision.target}
        # These are the pre-existing qualification probe limits, not a new gain.
        sent = np.clip(requested, self.last-.75, self.last+.75)
        sent = np.clip(sent, q-3., q+3.)
        sent = np.clip(sent, LOW, HIGH)
        return sent, contact

    def commit(self, sent):
        self.last = self.pose(sent)


class StopWatchdog:
    """Independent host watchdog/ESC; cannot replace a physical power stop."""
    def __init__(self, buses, *, key_pressed=lambda: False, timeout=.4, stop_reason='Operator pressed ESC'):
        self.buses = buses
        self.key_pressed = key_pressed
        self.stop_reason = stop_reason
        self.timeout = timeout
        self.lock = threading.RLock()
        self.abort = threading.Event()
        self.done = threading.Event()
        self.enable_attempted = False
        self.last_progress = time.monotonic()
        self.reason = None
        self.report = None
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def check(self):
        if self.abort.is_set():
            raise RuntimeError(self.reason or 'Stop requested')

    def pulse(self):
        self.check()
        self.last_progress = time.monotonic()

    def _watch(self):
        while not self.done.wait(.02):
            if self.key_pressed():
                self.reason = self.stop_reason
            elif self.enable_attempted and time.monotonic()-self.last_progress > self.timeout:
                self.reason = 'Control progress watchdog expired'
            else:
                continue
            self.abort.set()
            print('STOP: '+self.reason, flush=True)
            if self.enable_attempted:
                if self.lock.acquire(timeout=.15):
                    try:
                        self.report = disable_and_verify(self.buses)
                    finally:
                        self.lock.release()
                else:
                    self.report = {'physical_stop_required': True, 'error': 'Serial owner unresponsive'}
                if self.report.get('physical_stop_required'):
                    print('PHYSICAL POWER STOP REQUIRED: torque-off not verified', flush=True)
            return

    def finish(self):
        self.done.set()
        self.thread.join(timeout=2.)
        if self.thread.is_alive():
            raise RuntimeError('Watchdog shutdown pending; physical stop required')
