import unittest

from contact_aware_gripper import configure_haptic, engage_haptic, release_haptic, restore_haptic_limit


class FakeBus:
    def __init__(self):
        self.registers = {
            "Max_Torque_Limit": 500,
            "Torque_Limit": 500,
            "Goal_Position": 0.0,
            "Torque_Enable": 0,
            "Lock": 0,
        }

    def read(self, name, motor, **_kwargs):
        self._assert_gripper(motor)
        return self.registers[name]

    def write(self, name, motor, value, **_kwargs):
        self._assert_gripper(motor)
        self.registers[name] = value

    def enable_torque(self, motor, **_kwargs):
        self._assert_gripper(motor)
        self.registers["Torque_Enable"] = 1
        self.registers["Lock"] = 1

    def disable_torque(self, motor, **_kwargs):
        self._assert_gripper(motor)
        self.registers["Torque_Enable"] = 0
        self.registers["Lock"] = 0

    @staticmethod
    def _assert_gripper(motor):
        if motor != "gripper":
            raise AssertionError(f"Haptic control touched non-gripper motor: {motor}")


class HapticControlTest(unittest.TestCase):
    def test_configure_engage_release_restore(self):
        bus = FakeBus()
        original = configure_haptic(bus, 100)
        self.assertEqual(original, 500)
        self.assertEqual(bus.registers["Max_Torque_Limit"], 500)
        self.assertEqual(bus.registers["Torque_Limit"], 100)

        engage_haptic(bus, 42.5, 100)
        self.assertEqual(bus.registers["Goal_Position"], 42.5)
        self.assertEqual(bus.registers["Torque_Enable"], 1)

        release_haptic(bus)
        self.assertEqual(bus.registers["Torque_Enable"], 0)

        restore_haptic_limit(bus, original)
        self.assertEqual(bus.registers["Torque_Enable"], 0)
        self.assertEqual(bus.registers["Torque_Limit"], 500)


if __name__ == "__main__":
    unittest.main()
