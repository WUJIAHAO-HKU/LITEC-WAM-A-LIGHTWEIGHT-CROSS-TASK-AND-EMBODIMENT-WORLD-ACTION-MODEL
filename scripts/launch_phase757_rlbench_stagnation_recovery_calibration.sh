#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER=results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt
P751=results/phase751_rlbench_high_precision_point_residual_calibration
OUT=results/phase757_rlbench_stagnation_point_recovery_calibration
mkdir -p "$OUT"
while [[ ! -s "$P751/decision.json" ]]; do sleep 15; done

rejected() {
  "$PY" - "$1" <<'PY'
import json,sys
d=json.load(open('results/phase751_rlbench_high_precision_point_residual_calibration/decision.json'))
raise SystemExit(0 if not d['decisions'][sys.argv[1]]['accepted'] else 1)
PY
}
run_one() {
  local short="$1" horizon="$2" weight="$3" code="$4" port="$5" display="$6"
  local out="$OUT/${short}_h${horizon}_w${code}"
  mkdir -p "$out"
  PHASE751_TASK="$short" PHASE751_HORIZON="$horizon" PHASE751_WEIGHT="$weight" \
  PHASE751_WINDOW=12 PHASE751_THRESHOLD=0.003 PHASE751_MIN_STEP=20 \
  PHASE751_COOLDOWN=8 PHASE751_MAX_TRIGGERS=8 \
    "$PY" -u scripts/run_phase751_rlbench_high_precision_point_residual_calibration.py \
      --adapter "$ADAPTER" --out "$out" --parallel 1 \
      --port-base "$port" --display-base "$display" > "$out/console.log" 2>&1
}

pids=(); slot=0
for short in plug put; do
  if rejected "$short"; then
    for horizon in 2 4; do
      for spec in '0.25 25' '0.50 50'; do
        read -r weight code <<< "$spec"
        port=$((41000 + slot * 20)); display=$((8100 + slot * 20))
        run_one "$short" "$horizon" "$weight" "$code" "$port" "$display" & pids+=("$!")
        slot=$((slot + 1))
      done
    done
  fi
done
status=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then status=1; fi; done
if [[ "$status" -eq 0 && "${#pids[@]}" -gt 0 ]]; then
  "$PY" scripts/select_phase757_rlbench_stagnation_recovery_calibration.py \
    > "$OUT/decision.console.log" 2>&1
fi
exit "$status"
