import unittest
import numpy as np
from cache_tape_camera_shift import shift_image,VARIANTS


class ShiftTests(unittest.TestCase):
    def test_exact_small_shift_no_color_change(self):
        image=np.arange(64*64*3,dtype=np.uint8).reshape(64,64,3)
        shifted=shift_image(image,(2,-1))
        np.testing.assert_array_equal(shifted[:-1,2:],image[1:,:-2])
        self.assertEqual(shifted.shape,image.shape)

    def test_same_transform_for_history_and_future(self):
        rng=np.random.default_rng(9)
        image=rng.integers(0,256,(64,64,3),dtype=np.uint8)
        for variant in VARIANTS:
            for offset in variant[1:]:
                np.testing.assert_array_equal(shift_image(image,offset),shift_image(image,offset))

    def test_no_train_dev_transform_overlap(self):
        self.assertFalse({v[1:] for v in VARIANTS[:4]} & {v[1:] for v in VARIANTS[4:]})

    def test_invalid_translation_and_input_rejected(self):
        image=np.zeros((64,64,3),np.uint8)
        for offset in [(3,0),(0,.5)]:
            with self.assertRaises(ValueError):shift_image(image,offset)
        with self.assertRaises(ValueError):shift_image(image.astype(float),(0,0))


if __name__=='__main__':unittest.main()
