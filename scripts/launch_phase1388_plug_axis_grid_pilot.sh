#!/usr/bin/env bash
set -euo pipefail

WORK=/root/blockdata/SparseRoute-WAM-Paper
RL=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
OUT=/root/blockdata1/eiwam_rlbench_results/phase1388_plug_axis_grid_pilot
PY="$RL/env/conda-prefix/bin/python"
MANIFEST="$WORK/manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
SCRIPT="$WORK/scripts/collect_phase1362_rlbench_plug_perturbed_geometry.py"

export COPPELIASIM_ROOT="$RL/simulator/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:$RL/vendor/system-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"

mkdir -p "$OUT/shard_00_07"
xvfb-run -a -s '-screen 0 1280x1024x24' "$PY" -u "$SCRIPT" \
  --manifest "$MANIFEST" \
  --episode-start 0 --episode-end 7 \
  --samples-per-episode 12 \
  --retreat-frames 10 \
  --max-translation-m 0.025 \
  --max-rotation-rad 0.0 \
  --sampling-mode insertion_axis_grid \
  --out "$OUT/shard_00_07"
