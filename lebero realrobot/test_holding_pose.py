import unittest
from bottle_task_control import interpolate_holding_pose


class HoldingPoseTests(unittest.TestCase):
    def test_loaded_unchanged_joints_keep_the_command_not_encoder(self):
        measured = {'left': {'elbow_flex': 41., 'gripper': 40.}, 'right': {'shoulder_lift': 3.}}
        commanded = {'left': {'elbow_flex': 38., 'gripper': 38.5}, 'right': {'shoulder_lift': 0.}}
        target = {'left': {'elbow_flex': 38., 'gripper': 50.}, 'right': {'shoulder_lift': 0.}}
        mid = interpolate_holding_pose(measured, commanded, target, .5)
        self.assertEqual(mid['left']['elbow_flex'], 38.)
        self.assertEqual(mid['left']['gripper'], 45.)
        self.assertEqual(mid['right']['shoulder_lift'], 0.)
        self.assertEqual(interpolate_holding_pose(measured, commanded, target, 1.), target)

    def test_invalid_fraction(self):
        for alpha in (-1, 2, float('nan')):
            with self.assertRaises(ValueError):
                interpolate_holding_pose({}, {}, {}, alpha)


if __name__ == '__main__':
    unittest.main()
