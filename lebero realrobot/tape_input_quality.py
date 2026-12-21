"""Reject effectively unobservable images for this fixed tabletop task.

This conservative gross-failure check is not object detection or a guarantee
that a visible target is reachable. It never adjusts or brightens an image.
"""
import cv2
import numpy as np


def validate_rgb_visibility(rgb,role):
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError(f'{role}: invalid RGB observation')
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mean=float(gray.mean());std=float(gray.std());black=float((gray<16).mean())
    if (mean<8 and black>.95) or std<1:
        raise ValueError(f'{role}: image unobservable (mean={mean:.2f}/255, dark_fraction={black:.3f}, std={std:.2f}); no action proposal')
    return dict(mean_gray=mean,std_gray=std,fraction_below_16=black)
