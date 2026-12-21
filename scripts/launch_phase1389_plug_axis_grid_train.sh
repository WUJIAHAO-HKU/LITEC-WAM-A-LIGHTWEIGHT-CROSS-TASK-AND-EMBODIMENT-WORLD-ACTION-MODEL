#!/usr/bin/env bash
set -euo pipefail

WORK=/root/blockdata/SparseRoute-WAM-Paper
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
OUT=/root/blockdata1/eiwam_rlbench_results/phase1389_plug_axis_grid_train
PY="$RL/env/conda-prefix/bin/python"
MANIFEST="$WORK/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
SCRIPT="$WORK/scripts/collect_phase1362_rlbench_plug_perturbed_geometry.py"

export COPPELIASIM_ROOT="$RL/simulator/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:$RL/vendor/system-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"

mkdir -p "$OUT"
pids=()
for range in 00_07 08_15 16_23 24_31 32_39 40_47 48_55 56_63; do
  start="${range%_*}"
  end="${range#*_}"
  shard="$OUT/shard_$range"
  mkdir -p "$shard"
  xvfb-run -a -s '-screen 0 1280x1024x24' "$PY" -u "$SCRIPT" \
    --manifest "$MANIFEST" \
    --episode-start "$((10#$start))" --episode-end "$((10#$end))" \
    --samples-per-episode 12 \
    --retreat-frames 10 \
    --max-translation-m 0.025 \
    --max-rotation-rad 0.0 \
    --sampling-mode insertion_axis_grid \
    --out "$shard" >"$OUT/shard_$range.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
