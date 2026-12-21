#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
RL_ROOT=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench
PYTHON=/root/miniconda3/envs/libero/bin/python
DATA="$ROOT/data/rlbench_mt15_rgbd_close_fridge_trainselect_v1"
CACHE="$ROOT/data/rlbench_mt15_point_cache_close_fridge_g16_v1"
OUT="$ROOT/results/phase661_rlbench_close_fridge_rgbd_collection"
CACHE_SUMMARY="$ROOT/results/phase661_rlbench_close_fridge_point_cache/summary.json"
MANIFEST="$ROOT/manifests/rlbench_eiwam_mt15_v1.json"

mkdir -p "$OUT/logs" "$DATA" "$CACHE" "$RL_ROOT/cache/xdg-runtime"
chmod 700 "$RL_ROOT/cache/xdg-runtime"
export PYTHONPATH="$ROOT/src:$ROOT/scripts"

pids=()
starts=(0 18 36 54)
ends=(18 36 54 72)
for slot in 0 1 2 3; do
  start="${starts[$slot]}"
  end="${ends[$slot]}"
  display=$((6800 + slot))
  (
    cd "$RL_ROOT"
    source env/activate_rlbench.sh
    bash env/start_xorg_headless.sh "$display"
    export DISPLAY=":$display"
    export XDG_RUNTIME_DIR="$RL_ROOT/cache/xdg-runtime"
    export RL_BENCHMARK_ROOT="$RL_ROOT"
    "$RL_SIM_PYTHON" "$ROOT/scripts/collect_phase661_close_fridge_rgbd.py" \
      --manifest "$MANIFEST" --output-root "$DATA" --tasks close_fridge \
      --episode-start "$start" --episode-end "$end" --image-size 64 \
      --display ":$display"
  ) > "$OUT/logs/range_${start}_${end}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
if [[ "$status" -ne 0 ]]; then
  echo "RGB-D collection failed; refusing to train" >&2
  exit "$status"
fi

"$PYTHON" - "$DATA" <<'PY'
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
files = sorted(root.glob("close_fridge/variation0/episode*.npz"))
if len(files) != 72:
    raise SystemExit(f"expected exactly 72 train+selection episodes, found {len(files)}")
for path in files:
    index = int(path.stem[len("episode"):])
    if index < 0 or index > 71:
        raise SystemExit(f"out-of-protocol episode: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "front_rgb", "wrist_rgb", "front_depth", "wrist_depth",
            "front_extrinsics", "front_intrinsics", "wrist_extrinsics",
            "wrist_intrinsics", "ee_pose", "gripper",
        }
        missing = required - set(data.files)
        if missing:
            raise SystemExit(f"{path}: missing {sorted(missing)}")
print("verified 72 protocol-safe close_fridge RGB-D episodes")
PY

"$PYTHON" -u "$ROOT/scripts/precompute_phase125_point_cache.py" \
  --data-root "$DATA" --cache-root "$CACHE" --workers 4 --grid-size 16 \
  --expected-episodes 72 --summary "$CACHE_SUMMARY"

exec bash "$ROOT/scripts/launch_phase661_rlbench_close_fridge_point_route.sh"
