#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PYTHON=/root/miniconda3/envs/libero/bin/python
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
DATA="$ROOT/data/rlbench_mt15_rgbd_pilot"
POINTS="$ROOT/data/rlbench_mt15_point_cache_g16"
BASE="$ROOT/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OUT="$ROOT/results/phase749_rlbench_high_precision_point_route"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"
mkdir -p "$OUT"

run_one() {
  local short="$1" task="$2" horizon="$3" seed="$4"
  local seed_out="$OUT/${short}_h${horizon}/seed_${seed}"
  mkdir -p "$seed_out"
  "$PYTHON" -u "$ROOT/scripts/train_phase126_rlbench_point_route.py" \
    --manifest "$MANIFEST" --data-root "$DATA" --point-cache-root "$POINTS" \
    --base-checkpoint "$BASE" --adapter-checkpoint "$ADAPTER" \
    --output-dir "$seed_out" --tasks "$task" \
    --train-episodes 64 --total-episodes 72 --horizon "$horizon" --grid-size 16 \
    --rank 384 --point-width 96 --queries 12 --steps 8000 --batch-size 192 \
    --workers 2 --eval-every 200 --learning-rate 1.5e-4 \
    --gripper-transition-weight 40 --motion-balanced-sampling \
    --motion-sampling-boost 6 --transition-sampling-boost 12 \
    --progress-condition --seed "$seed" > "$seed_out/train.log" 2>&1
}

pids=()
run_one plug plug_charger_in_power_supply 2 20260931 & pids+=("$!")
run_one plug plug_charger_in_power_supply 2 20260932 & pids+=("$!")
run_one plug plug_charger_in_power_supply 4 20260933 & pids+=("$!")
run_one plug plug_charger_in_power_supply 4 20260934 & pids+=("$!")
run_one put put_umbrella_in_umbrella_stand 2 20260935 & pids+=("$!")
run_one put put_umbrella_in_umbrella_stand 2 20260936 & pids+=("$!")
run_one put put_umbrella_in_umbrella_stand 4 20260937 & pids+=("$!")
run_one put put_umbrella_in_umbrella_stand 4 20260938 & pids+=("$!")

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
if [[ "$status" -eq 0 ]]; then
  "$PYTHON" "$ROOT/scripts/select_phase749_rlbench_high_precision_point_route.py"
fi
exit "$status"
