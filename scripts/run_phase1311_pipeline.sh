#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
OUTPUT_TAG=phase1311_world_loss_generalization \
NUM_TRIALS=5 STATE_INDICES="5 6 7 8 9" PORT_BASE=18300 \
  bash scripts/run_phase1310_world_loss_generalization.sh
/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11 \
  scripts/aggregate_phase1311_world_loss_combined.py
