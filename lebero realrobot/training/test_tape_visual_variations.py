import json
import unittest
import numpy as np
from tape_visual_variations import VARIANTS, view, transform


class VariationTests(unittest.TestCase):
    def setUp(self):self.im=np.random.default_rng(11).integers(0,256,(64,64,3),dtype=np.uint8)
    def test_identity_exact(self):np.testing.assert_array_equal(self.im,transform(self.im,view()))
    def test_split_disjoint(self):
        signature=lambda x:json.dumps([x['global_view'],x['wrist_view']],sort_keys=True)
        train={signature(x) for x in VARIANTS if x['split']=='train'}
        dev={signature(x) for x in VARIANTS if x['split']=='dev'}
        self.assertEqual(len(train),24);self.assertEqual(len(dev),6);self.assertFalse(train&dev)
    def test_temporally_identical_deterministic(self):
        for spec in VARIANTS:
            for role in ('global_view','wrist_view'):
                a=transform(self.im,spec[role]);b=transform(self.im,spec[role])
                np.testing.assert_array_equal(a,b);self.assertEqual(a.dtype,np.uint8)
    def test_independent_view_keeps_other_exact(self):
        spec=VARIANTS[0]
        self.assertFalse(np.array_equal(self.im,transform(self.im,spec['global_view'])))
        np.testing.assert_array_equal(self.im,transform(self.im,spec['wrist_view']))
    def test_shift_does_not_flip_or_change_colours(self):
        out=transform(self.im,view(dx=-8,dy=-1))
        np.testing.assert_array_equal(out[:-1,:-8],self.im[1:,8:])
    def test_invalid_rejected(self):
        for spec in (view(dx=9),view(dx=.5),view(gain=3),view(gamma=float('nan'))):
            with self.assertRaises(ValueError):transform(self.im,spec)


if __name__=='__main__':unittest.main()
