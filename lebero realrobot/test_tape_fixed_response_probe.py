import unittest
from tape_fixed_response_probe import fixed_target


class FixedTargetTests(unittest.TestCase):
    def test_finite_bounded_ramp_and_hold(self):
        for direction in (-1,1):
            self.assertEqual(fixed_target(20,1.5*direction,0),20)
            self.assertAlmostEqual(fixed_target(20,1.5*direction,.1),20+.2*direction)
            self.assertEqual(fixed_target(20,1.5*direction,100),20+1.5*direction)

    def test_invalid_inputs_rejected(self):
        for start,delta,t in [(0,0,1),(0,3.01,1),(0,float('nan'),1),(100,1,1),(0,1,-1)]:
            with self.assertRaises(ValueError):fixed_target(start,delta,t)


if __name__=='__main__':unittest.main()
