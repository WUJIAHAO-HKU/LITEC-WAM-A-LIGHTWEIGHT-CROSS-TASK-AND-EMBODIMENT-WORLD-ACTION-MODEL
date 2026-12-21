"""Bounded soft-bottle squeeze policy. Encoder closure is NOT grasp success.

RAM output limits are 300 -> 350 -> 400 (raw), never above the existing EEPROM
ceiling. The driver restores the original RAM output limit after the 2.4-second
pulse and retains the tighter position target. No EEPROM, gain, current/overload
protection registers are changed.
Temperatures are guarded by a conservative application threshold, not a claim
about the servo's factory shutdown setting. No automatic repeated escalation.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class SqueezeDecision:
    target: float
    torque_limit: int
    preload: float
    event: str
    done: bool = False


class BottleSqueeze:
    def __init__(self, contact_position: float, prior_target: float, maximum: int, start: float):
        if not all(math.isfinite(x) for x in (contact_position, prior_target, maximum, start)):
            raise ValueError("Nonfinite squeeze input")
        if not 20 <= contact_position <= 65 or not .5 <= contact_position-prior_target <= 4:
            raise ValueError("Requires visually confirmed bottle contact with a closing preload")
        if not 300 <= maximum <= 1000:
            raise ValueError("Invalid existing torque ceiling")
        self.contact = contact_position
        self.start = start
        self.maximum = int(maximum)
        self.last_target = prior_target
        self.last_time = start
        self.stopped = False

    def update(self, *, now: float, position: float, temperature: float, status: int,
               torque_enabled: int, frame_age: float) -> SqueezeDecision:
        if self.stopped:
            raise ValueError("Squeeze ended; do not automatically retry")
        if not all(math.isfinite(x) for x in (now,position,temperature,status,torque_enabled,frame_age)):
            raise ValueError("Nonfinite feedback")
        if now < self.last_time or not 0 <= frame_age <= .6 or not 0 <= position <= 100:
            raise ValueError("Invalid clock, frame age or position")
        if status != 0 or torque_enabled != 1 or temperature >= 55:
            raise ValueError(f"Motor status={status}, torque_enabled={torque_enabled}, temperature={temperature}; requires status=0, torque=1, temperature<55")
        elapsed = now-self.start
        closure = self.contact-position
        if closure < -1:
            raise ValueError("Unexpected gripper opening")
        if closure >= 4:
            # Do not keep chasing collapse. Hold the current position and require
            # visual inspection; apparent closure may also be object escape.
            self.stopped = True
            return SqueezeDecision(position, min(300,self.maximum), 1.5, "closure_limit_inspect_object", True)
        stage = min(2, int(elapsed/.6))
        preload = (2.,3.,4.)[stage]
        limit = min((300,350,400)[stage], self.maximum)
        desired = max(self.contact-6., position-preload, 0.)
        # Limit target speed using actual elapsed time, independent of read rate.
        dt = min(.2, now-self.last_time)
        target = max(desired, self.last_target-3.*dt)
        self.last_time, self.last_target = now,target
        done = elapsed >= 2.4
        if done:
            self.stopped = True
        return SqueezeDecision(target,limit,preload,
                               "squeeze_complete_lift_unverified" if done else f"squeeze_stage_{stage+1}", done)


def execute_bottle_squeeze(bus, *, position_reader, prior_target, live_frame_age,
                          write_target, emit, now=time.monotonic, sleep=time.sleep):
    """Apply one observed squeeze; always restore the original RAM limit.

    Serial writes remain on the caller's control thread. Does not enable torque,
    open a camera, change EEPROM, move the arm, or infer grasp success.
    """
    prior_limit = int(bus.read("Torque_Limit", "gripper", normalize=False))
    if prior_limit != 300:
        raise ValueError("Bottle squeeze requires the expected 300 raw starting limit")
    maximum = int(bus.read("Max_Torque_Limit", "gripper", normalize=False))
    contact = position_reader()
    model = BottleSqueeze(contact, prior_target, maximum, now())
    attempted_write = False
    try:
        while True:
            age = live_frame_age()
            position = position_reader()
            feedback = {name:int(bus.read(name,"gripper",normalize=False,num_retry=2)) for name in
                        ("Present_Temperature","Present_Current","Present_Load","Status","Torque_Enable")}
            decision = model.update(now=now(),position=position,temperature=feedback["Present_Temperature"],
                       status=feedback["Status"],torque_enabled=feedback["Torque_Enable"],frame_age=age)
            attempted_write = True
            bus.write("Torque_Limit","gripper",decision.torque_limit,normalize=False,num_retry=2)
            if bus.read("Torque_Limit","gripper",normalize=False) != decision.torque_limit:
                raise RuntimeError("Squeeze output limit readback mismatch")
            write_target(decision.target)
            emit({**decision.__dict__,"actual":position,"encoder_closure":contact-position,"raw_feedback":feedback})
            if decision.done:
                return decision, position_reader()
            sleep(.1)
    finally:
        if attempted_write:
            bus.write("Torque_Limit","gripper",prior_limit,normalize=False,num_retry=2)
            if bus.read("Torque_Limit","gripper",normalize=False) != prior_limit:
                raise RuntimeError("Squeeze output limit restoration failed")
