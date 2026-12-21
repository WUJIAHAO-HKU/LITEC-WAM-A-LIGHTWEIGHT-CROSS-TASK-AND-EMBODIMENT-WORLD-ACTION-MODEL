#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
RL_ROOT=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
RL_SIM_PYTHON="$RL_ROOT/env/conda-prefix/bin/python"
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_v1.json"
OUT="$ROOT/results/phase729_rlbench_rgbd_tail_accelerators"

mkdir -p "$OUT/logs" "$RL_ROOT/cache/xdg-runtime"
chmod 700 "$RL_ROOT/cache/xdg-runtime"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

tasks=(
  plug_charger_in_power_supply plug_charger_in_power_supply
  plug_charger_in_power_supply plug_charger_in_power_supply
  put_umbrella_in_umbrella_stand put_umbrella_in_umbrella_stand
  put_umbrella_in_umbrella_stand put_umbrella_in_umbrella_stand
)
data_roots=(
  "$ROOT/data/rlbench_mt15_rgbd_plug_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_plug_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_plug_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_plug_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_put_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_put_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_put_trainselect_v1"
  "$ROOT/data/rlbench_mt15_rgbd_put_trainselect_v1"
)
starts=(14 28 49 67 10 28 46 64)
ends=(18 36 54 72 18 36 54 72)

pids=()
for slot in $(seq 0 7); do
  task="${tasks[$slot]}"
  data="${data_roots[$slot]}"
  start="${starts[$slot]}"
  end="${ends[$slot]}"
  display=$((7490 + slot))
  (
    cd "$RL_ROOT"
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "$display"
    export DISPLAY=":$display"
    export XDG_RUNTIME_DIR="$RL_ROOT/cache/xdg-runtime"
    export RL_BENCHMARK_ROOT="$RL_ROOT"
    "$RL_SIM_PYTHON" "$ROOT/scripts/collect_phase661_close_fridge_rgbd.py" \
      --manifest "$MANIFEST" --output-root "$data" --tasks "$task" \
      --episode-start "$start" --episode-end "$end" --image-size 64 \
      --display ":$display"
  ) > "$OUT/logs/${task}_${start}_${end}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
