"""Conservative application headroom, not a factory operating-limit claim.

STS3215-C018 specification section 7-11 and this rig's readback: 70 C trip.
Start <=52 C, with >=18 C margin to the *read* hardware limit. The separate
55 C squeeze cutoff is unchanged. No register is written here.
"""
import math


def check_start_temperatures(temperatures, limits):
    expected = {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"}
    if set(temperatures) != {"left", "right"} or set(limits) != {"left", "right"}:
        raise ValueError("Both arms' thermal readings required")
    for side in temperatures:
        if set(temperatures[side]) != expected or set(limits[side]) != expected:
            raise ValueError("Complete six-joint thermal readings required")
        for joint, temperature in temperatures[side].items():
            limit = limits[side][joint]
            if not math.isfinite(temperature) or not math.isfinite(limit):
                raise ValueError("Nonfinite temperature or limit")
            if limit != 70:
                raise ValueError(f"{side}/{joint}: hardware thermal limit differs from verified 70 C")
            if not 0 <= temperature <= min(52, limit-18):
                raise ValueError(f"{side}/{joint}: insufficient startup thermal margin ({temperature} C)")
