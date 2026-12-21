#!/usr/bin/env bash
set -euo pipefail

root=/root/blockdata/SparseRoute-WAM-Paper
run_id=3a932e9d-52bc-4792-8de8-77a6e96532c9
out="$root/results/official_scored_table30_v2/live_frames_${run_id}"
pid_file="$root/results/official_scored_table30_v2/live_capture.pid"
log="$root/results/official_scored_table30_v2/live_capture.log"

: "${ROBOCHALLENGE_USER_TOKEN:?ROBOCHALLENGE_USER_TOKEN is required}"
mapfile -t workers < <(pgrep -f '^/root/miniconda3/envs/libero/bin/python -u demo.py --checkpoint .*/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt' || true)
[[ "${#workers[@]}" -eq 1 ]]
mkdir -p "$out"
nohup /root/miniconda3/envs/libero/bin/python \
  "$root/scripts/capture_robochallenge_live_frames.py" \
  --robot-id 26 --worker-pid "${workers[0]}" --run-id "$run_id" \
  --output "$out" --interval 3 \
  >"$log" 2>&1 < /dev/null &
echo "$!" > "$pid_file"
printf 'capture_pid=%s output=%s\n' "$!" "$out"
