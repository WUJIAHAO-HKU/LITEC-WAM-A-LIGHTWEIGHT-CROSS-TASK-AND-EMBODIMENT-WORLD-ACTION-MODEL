import unittest
import numpy as np
from scene_alignment_viewer import difference,heatmap,References,small

class Tests(unittest.TestCase):
    def test_identical_zero(self):
        im=np.full((120,160,3),100,np.float32)
        self.assertEqual(float(difference(im,im).max()),0)

    def test_brightness_option_does_not_warp(self):
        im=np.full((120,160,3),100,np.float32)
        self.assertEqual(float(difference(im,im+20).mean()),20)
        self.assertEqual(float(difference(im,im+20,True).max()),0)

    def test_fixed_blue_red_scale(self):
        colors=heatmap(np.array([[0,64,128]],np.float32))
        np.testing.assert_array_equal(colors[0,1],colors[0,2])
        self.assertGreater(int(colors[0,0,0]),int(colors[0,0,2]))
        self.assertGreater(int(colors[0,1,2]),int(colors[0,1,0]))

    def test_nearest_and_roi(self):
        ref=References.__new__(References)
        ref.images=np.stack([np.zeros((120,160,3),np.float32),np.full((120,160,3),100,np.float32)])
        live=np.zeros((120,160,3),np.uint8);live[:40,:40]=100
        self.assertEqual(ref.match(live)[0],0)
        self.assertEqual(ref.match(live,(5,5,35,35))[0],1)

if __name__=='__main__':unittest.main()
