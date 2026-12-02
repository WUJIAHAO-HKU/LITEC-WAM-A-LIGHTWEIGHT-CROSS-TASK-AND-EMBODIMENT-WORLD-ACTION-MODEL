"""Pure contact-aware gripper clutch used by SO-101 teleoperation.

The detector is intentionally kinematic: it latches when the follower stops
while the requested position remains separated from feedback.  This avoids a
hardware-specific current threshold and therefore does not require per-object
sampling.  Current/load telemetry can be logged separately for validation.
"""

import math
from dataclasses import dataclass


GRIPPER = "gripper"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class GripperDecision:
    target: float
    event: str | None = None
    engage_haptic: bool = False
    release_haptic: bool = False
    rebase: bool = False


class ContactAwareGripper:
    """Contact latch, bounded preload, anti-windup and reverse release."""

    def __init__(
        self,
        *,
        gap_threshold: float = 2.0,
        motion_epsilon: float = 0.25,
        confirmation_cycles: int = 4,
        preload: float = 0.5,
        release_travel: float = 2.0,
        contact_loss_travel: float = 0.35,
        contact_loss_cycles: int = 2,
        recovery_step: float = 0.5,
    ) -> None:
        if gap_threshold <= 0 or motion_epsilon < 0 or confirmation_cycles < 1:
            raise ValueError("Invalid contact detector parameters")
        if preload < 0 or release_travel <= 0:
            raise ValueError("Invalid preload or release travel")
        if contact_loss_travel <= 0 or contact_loss_cycles < 1 or recovery_step <= 0:
            raise ValueError("Invalid contact-loss or recovery parameters")
        self.gap_threshold = float(gap_threshold)
        self.motion_epsilon = float(motion_epsilon)
        self.confirmation_cycles = int(confirmation_cycles)
        self.preload = float(preload)
        self.release_travel = float(release_travel)
        self.contact_loss_travel = float(contact_loss_travel)
        self.contact_loss_cycles = int(contact_loss_cycles)
        self.recovery_step = float(recovery_step)
        self.latched = False
        self.hold_target = 0.0
        self.contact_direction = 0.0
        self.leader_contact = 0.0
        self._last_follower: float | None = None
        self._stationary_cycles = 0
        self._contact_follower = 0.0
        self._contact_loss_cycles = 0
        self._recovery_bias = 0.0

    def _start_recovery(self, *, desired: float, follower: float, event: str) -> GripperDecision:
        """Release without permanently changing the calibrated leader/follower mapping."""
        self.latched = False
        self._stationary_cycles = 0
        self._contact_loss_cycles = 0
        self._last_follower = follower
        # Make the first released command exactly equal to feedback (bumpless),
        # then decay this temporary bias back to the original mapping.
        self._recovery_bias = follower - desired
        return GripperDecision(
            target=follower,
            event=event,
            release_haptic=True,
        )

    def update(self, *, leader: float, desired: float, follower: float) -> GripperDecision:
        leader = float(leader)
        desired = _clamp(float(desired))
        follower = _clamp(float(follower))

        if self.latched:
            release_displacement = self.contact_direction * (leader - self.leader_contact)
            if release_displacement <= -self.release_travel:
                return self._start_recovery(desired=desired, follower=follower, event="released")

            # The hold command contains a very small preload. If the object is
            # removed, the follower starts moving in the previously blocked
            # direction. Two consecutive observations distinguish that from
            # encoder jitter and automatically clear the virtual wall.
            freed_motion = self.contact_direction * (follower - self._contact_follower)
            if freed_motion >= self.contact_loss_travel:
                self._contact_loss_cycles += 1
            else:
                self._contact_loss_cycles = 0
            if self._contact_loss_cycles >= self.contact_loss_cycles:
                return self._start_recovery(desired=desired, follower=follower, event="contact_lost")
            self._last_follower = follower
            return GripperDecision(target=self.hold_target)

        # A release never creates a new permanent offset. The temporary bias
        # makes release continuous and then converges back to the calibrated
        # absolute mapping at a bounded rate.
        if self._recovery_bias > 0:
            self._recovery_bias = max(0.0, self._recovery_bias - self.recovery_step)
        elif self._recovery_bias < 0:
            self._recovery_bias = min(0.0, self._recovery_bias + self.recovery_step)
        commanded = _clamp(desired + self._recovery_bias)

        if self._last_follower is None:
            follower_motion = float("inf")
        else:
            follower_motion = abs(follower - self._last_follower)
        gap = commanded - follower
        stalled_against_target = abs(gap) >= self.gap_threshold and follower_motion <= self.motion_epsilon
        self._stationary_cycles = self._stationary_cycles + 1 if stalled_against_target else 0
        self._last_follower = follower

        if self._stationary_cycles < self.confirmation_cycles:
            return GripperDecision(target=commanded)

        self.contact_direction = 1.0 if gap > 0 else -1.0
        self.hold_target = _clamp(follower + self.contact_direction * self.preload)
        self.leader_contact = leader
        self._contact_follower = follower
        self._contact_loss_cycles = 0
        self.latched = True
        self._stationary_cycles = 0
        return GripperDecision(
            target=self.hold_target,
            event="contact",
            engage_haptic=True,
        )


def configure_haptic(bus, torque_limit: int) -> int:
    """Configure the RAM torque limit and return its previous value.

    ``Max_Torque_Limit`` is an EEPROM ceiling, whereas ``Torque_Limit`` is the
    active RAM register on STS3215. Rewriting only the EEPROM ceiling did not
    reliably change the force felt during the current session.
    """
    maximum = int(bus.read("Max_Torque_Limit", GRIPPER, normalize=False, num_retry=2))
    if torque_limit > maximum:
        raise RuntimeError(f"Requested haptic torque {torque_limit} exceeds EEPROM maximum {maximum}")
    original = int(bus.read("Torque_Limit", GRIPPER, normalize=False, num_retry=2))
    bus.write("Torque_Limit", GRIPPER, torque_limit, normalize=False, num_retry=2)
    actual = int(bus.read("Torque_Limit", GRIPPER, normalize=False, num_retry=2))
    if actual != torque_limit:
        raise RuntimeError(f"Leader gripper runtime torque limit write failed: {actual} != {torque_limit}")
    return original


def engage_haptic(bus, leader_position: float, torque_limit: int) -> None:
    """Create a low-torque virtual wall at the leader's detected contact pose."""
    bus.write("Goal_Position", GRIPPER, leader_position, num_retry=2)
    seeded = float(bus.read("Goal_Position", GRIPPER, num_retry=2))
    if not math.isfinite(seeded) or abs(seeded - leader_position) > 0.5:
        raise RuntimeError(f"Leader gripper haptic goal seed failed: {seeded} vs {leader_position}")
    bus.enable_torque(GRIPPER, num_retry=2)
    # Some STS3215 firmware reloads this RAM register when torque is enabled.
    bus.write("Torque_Limit", GRIPPER, torque_limit, normalize=False, num_retry=2)
    if bus.read("Torque_Enable", GRIPPER, normalize=False, num_retry=2) != 1:
        raise RuntimeError("Leader gripper haptic torque did not enable")
    actual_limit = int(bus.read("Torque_Limit", GRIPPER, normalize=False, num_retry=2))
    if actual_limit != torque_limit:
        raise RuntimeError(f"Leader gripper haptic torque is {actual_limit}, expected {torque_limit}")


def release_haptic(bus) -> None:
    bus.disable_torque(GRIPPER, num_retry=2)
    if bus.read("Torque_Enable", GRIPPER, normalize=False, num_retry=2) != 0:
        raise RuntimeError("Leader gripper haptic torque did not disable")


def restore_haptic_limit(bus, original: int) -> None:
    bus.disable_torque(GRIPPER, num_retry=5)
    bus.write("Torque_Limit", GRIPPER, original, normalize=False, num_retry=2)
    actual = int(bus.read("Torque_Limit", GRIPPER, normalize=False, num_retry=2))
    if actual != original:
        raise RuntimeError(f"Leader gripper torque limit restore failed: {actual} != {original}")
