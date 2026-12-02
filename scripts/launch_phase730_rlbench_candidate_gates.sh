#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/miniconda3/envs/libero/bin/python
ADAPTER="$ROOT/results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"

wait_for_file() {
  local path="$1"
  while [[ ! -s "$path" ]]; do sleep 5; done
}

run_plug_gate() {
  local fit="$ROOT/results/phase722_rlbench_plug_carry_offset/plug_carry_offset.json"
  local cal="$ROOT/results/phase723_rlbench_plug_carry_offset_calibration"
  local held="$ROOT/results/phase724_rlbench_plug_carry_offset_heldout"
  wait_for_file "$fit"
  if ! "$PY" - "$fit" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
b=float(d['selection_baseline_mean_endpoint_error_m'])
c=float(d['selection_corrected_mean_endpoint_error_m'])
ok=(d['train_route_offsets_available']>=56 and
    d['selection_query_offsets_available']>=7 and
    d['selection_correctable_episodes']>=7 and c<=b+1e-6)
print('plug_offline_gate',ok,'baseline',b,'corrected',c,
      'train_coverage',d['train_route_offsets_available'],
      'selection_coverage',d['selection_query_offsets_available'])
raise SystemExit(0 if ok else 1)
PY
  then return 0; fi
  mkdir -p "$cal"
  if [[ ! -s "$cal/summary.json" ]]; then
    cd "$ROOT"
    "$PY" -u scripts/run_phase723_rlbench_plug_carry_offset_calibration.py \
      --adapter "$ADAPTER" --out "$cal" --parallel 4 \
      --port-base 55820 --display-base 7530 > "$cal/launcher.log" 2>&1
  fi
  if "$PY" - "$cal/summary.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]));s=int(d['successes']);t=int(d['trials'])
print('plug_calibration',s,t)
raise SystemExit(0 if t==4 and s>=2 and int(d['errors'])==0 else 1)
PY
  then
    mkdir -p "$held"
    if [[ ! -s "$held/summary.json" ]]; then
      cd "$ROOT"
      "$PY" -u scripts/run_phase724_rlbench_plug_carry_offset_heldout.py \
        --adapter "$ADAPTER" --out "$held" --parallel 4 \
        --port-base 55840 --display-base 7540 > "$held/launcher.log" 2>&1
    fi
  fi
}

run_put_gate() {
  local fit="$ROOT/results/phase726_rlbench_put_distal_offset/put_distal_offset.json"
  local cal="$ROOT/results/phase727_rlbench_put_distal_offset_calibration"
  local held="$ROOT/results/phase728_rlbench_put_distal_offset_heldout"
  wait_for_file "$fit"
  if ! "$PY" - "$fit" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
b=float(d['selection_baseline_mean_endpoint_error_m'])
c=float(d['selection_corrected_mean_endpoint_error_m'])
ok=(d['train_route_offsets_available']>=48 and
    d['selection_query_offsets_available']>=6 and
    d['selection_correctable_episodes']>=6 and c<=0.95*b)
print('put_offline_gate',ok,'baseline',b,'corrected',c,
      'train_coverage',d['train_route_offsets_available'],
      'selection_coverage',d['selection_query_offsets_available'])
raise SystemExit(0 if ok else 1)
PY
  then return 0; fi
  mkdir -p "$cal"
  if [[ ! -s "$cal/summary.json" ]]; then
    cd "$ROOT"
    "$PY" -u scripts/run_phase727_rlbench_put_distal_offset_calibration.py \
      --adapter "$ADAPTER" --out "$cal" --parallel 4 \
      --port-base 55860 --display-base 7550 > "$cal/launcher.log" 2>&1
  fi
  if "$PY" - "$cal/summary.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]));s=int(d['successes']);t=int(d['trials'])
print('put_calibration',s,t)
raise SystemExit(0 if t==4 and s>=1 and int(d['errors'])==0 else 1)
PY
  then
    mkdir -p "$held"
    if [[ ! -s "$held/summary.json" ]]; then
      cd "$ROOT"
      "$PY" -u scripts/run_phase728_rlbench_put_distal_offset_heldout.py \
        --adapter "$ADAPTER" --out "$held" --parallel 4 \
        --port-base 55880 --display-base 7560 > "$held/launcher.log" 2>&1
    fi
  fi
}

run_plug_gate > "$ROOT/results/phase730.plug.log" 2>&1 &
plug_pid=$!
run_put_gate > "$ROOT/results/phase730.put.log" 2>&1 &
put_pid=$!
wait "$plug_pid"
wait "$put_pid"
