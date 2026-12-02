import unittest
from task_thermal_preflight import check_start_temperatures


class ThermalPreflightTests(unittest.TestCase):
    def readings(self, value):
        joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        return {s: {j: value for j in joints} for s in ("left", "right")}

    def test_bounded_start(self):
        check_start_temperatures(self.readings(52), self.readings(70))
        for value in (53, 55, float("nan"), -1):
            with self.assertRaises(ValueError):
                check_start_temperatures(self.readings(value), self.readings(70))

    def test_changed_protection_or_missing_readings(self):
        for limits in (self.readings(80), self.readings(60), {}):
            with self.assertRaises(ValueError):
                check_start_temperatures(self.readings(50), limits)
        with self.assertRaises(ValueError):
            check_start_temperatures({"left": {}, "right": {}}, self.readings(70))
