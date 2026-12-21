#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PORT=${1:-14491}
bash scripts/run_phase101_libero_retention.sh rlbench "$PORT"
bash scripts/run_phase101_libero_retention.sh arx5 "$PORT"
touch results/phase101_libero_closed_loop_retention.complete
