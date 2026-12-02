#!/usr/bin/env python3
"""Create a start/middle/end diagnostic strip from a recorded RLBench rollout."""

import sys

import imageio.v2 as imageio
import numpy as np


reader = imageio.get_reader(sys.argv[1])
frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
reader.close()
if not frames:
    raise RuntimeError("video has no frames")
print(f"frames={len(frames)} shape={frames[0].shape}")
for start, end in ((0, 100), (100, 200), (200, 300), (300, len(frames) - 1)):
    if end < len(frames):
        difference = np.abs(frames[end].astype(np.int16) - frames[start].astype(np.int16))
        print(f"frame_diff_{start}_{end}_mean_abs={float(difference.mean()):.4f}")
triptych = np.concatenate((frames[0], frames[len(frames) // 2], frames[-1]), axis=1)
imageio.imwrite(sys.argv[2], triptych)
