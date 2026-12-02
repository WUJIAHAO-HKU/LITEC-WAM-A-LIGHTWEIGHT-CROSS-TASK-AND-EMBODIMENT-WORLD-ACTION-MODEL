#!/usr/bin/env python3
"""Read-only compact inspection of an RLBench episode archive."""

import argparse
import json
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("archive")
args = parser.parse_args()
with np.load(args.archive, allow_pickle=False) as data:
    print(json.dumps({key: {"shape": data[key].shape, "dtype": str(data[key].dtype)}
                      for key in data.files}, indent=2))
