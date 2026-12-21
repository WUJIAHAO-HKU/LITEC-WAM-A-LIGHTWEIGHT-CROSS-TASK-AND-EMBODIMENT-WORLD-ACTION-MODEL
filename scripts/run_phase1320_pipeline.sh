#!/usr/bin/env bash
set -euo pipefail
cd /root/blockdata/SparseRoute-WAM-Paper
bash scripts/run_phase1320_world_rerank_pilot.sh
/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11 \
  scripts/aggregate_phase1320_world_rerank.py
