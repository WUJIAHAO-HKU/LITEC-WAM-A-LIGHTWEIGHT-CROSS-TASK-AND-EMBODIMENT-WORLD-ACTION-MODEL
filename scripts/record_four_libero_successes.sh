#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/blockdata/SparseRoute-WAM-Paper
PY=/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11
ENV_PY="$ROOT/envs/libero/bin/python"
MANIFEST="$ROOT/manifests/libero_spatial_object_v3_phase_language.json"
CHECKPOINT="$ROOT/results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260834/model_final.pt"
OUT="$ROOT/results/phase8_four_success_videos_hd512_total_matched_h776_seed20260834"
PORT=13134

export PYTHONPATH="$ROOT/src"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WAM_LIBERO_BRIDGE_DIR=/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/LIBERO/controlvla_eval

test -s "$CHECKPOINT"
test -s "$MANIFEST"
mkdir -p "$OUT/videos"

"$PY" "$ROOT/scripts/serve_sparse_wam_libero.py" \
  --checkpoint "$CHECKPOINT" --manifest "$MANIFEST" --port "$PORT" \
  --flow-steps 8 --memory-cap-gib 50 >"$OUT/server.log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 120); do
  if grep -q '"ready": true' "$OUT/server.log"; then ready=1; break; fi
  sleep 1
done
test "$ready" -eq 1

"$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_spatial --task-ids 0 3 --num-trials 1 \
  --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --policy-request-timeout 30 \
  --video-dir "$OUT/videos" --video-limit 1 --video-img-size 512 --no-trace \
  --results-json "$OUT/spatial_result.json" \
  --run-name phase8-four-success-spatial \
  --model-label total-matched-h776-seed20260834 --policy-seed 0

"$ENV_PY" "$ROOT/scripts/run_wam_libero_eval.py" \
  --suites libero_object --task-ids 1 9 --num-trials 1 \
  --initial-state-indices 0 --max-steps 300 --img-size 64 --use-wrist \
  --host 127.0.0.1 --port "$PORT" --policy-request-timeout 30 \
  --video-dir "$OUT/videos" --video-limit 1 --video-img-size 512 --no-trace \
  --results-json "$OUT/object_result.json" \
  --run-name phase8-four-success-object \
  --model-label total-matched-h776-seed20260834 --policy-seed 0

"$ENV_PY" - "$OUT" <<'PY'
import imageio.v2 as imageio
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = []
for result_name, suite in (
    ("spatial_result.json", "libero_spatial"),
    ("object_result.json", "libero_object"),
):
    document = json.loads((root / result_name).read_text())
    assert document["run"]["progress"]["status"] == "completed"
    for task in document[suite]["tasks"]:
        for rollout in task["rollouts"]:
            assert rollout["success"] is True
            video = root / rollout["video_path"]
            assert video.is_file() and video.stat().st_size > 0
            reader = imageio.get_reader(str(video))
            first_frame = reader.get_data(0)
            reader.close()
            assert first_frame.shape[:2] == (512, 512), first_frame.shape
            records.append(
                {
                    "suite": suite,
                    "task_id": task["task_id"],
                    "task_name": task["task_name"],
                    "initial_state_index": rollout["initial_state_index"],
                    "success": True,
                    "steps": rollout["steps"],
                    "video": str(video.relative_to(root)),
                    "video_bytes": video.stat().st_size,
                    "video_width": int(first_frame.shape[1]),
                    "video_height": int(first_frame.shape[0]),
                }
            )
assert len(records) == 4
(root / "verified_success_videos.json").write_text(
    json.dumps({"status": "verified", "count": 4, "records": records}, indent=2) + "\n"
)
print(json.dumps({"status": "verified", "count": 4, "output": str(root)}))
PY

cleanup
trap - EXIT
