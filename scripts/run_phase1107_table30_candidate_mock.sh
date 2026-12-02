#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
out=results/phase1107_table30_wipe_residual_candidate
mkdir -p "$out"
PYTHONPATH=scripts:src CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/envs/libero/bin/python \
  scripts/stress_eiwam_robochallenge_table30_v2_mock.py \
  --prompt \
  "Turn on the lamp." \
  "Hang the cup on the rack." \
  "Press the buttons in the following sequence: pink, blue, green, and then yellow." \
  "Wipe the stains off the desk with a rag." \
  "Water the potted plants." \
  "Find all the green blocks and put them into the basket." \
  "Put the 4 flowers into the vase." \
  --steps 10 \
  --calibration-map "$out/task_calibration_map.json" \
  --output "$out/exact_manifest_prompts.json" \
  >"$out/mock.log" 2>&1
printf 'MOCK_COMPLETE\n'
