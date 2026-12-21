#!/usr/bin/env bash
set -euo pipefail
ulimit -n 65536

cd /root/blockdata/SparseRoute-WAM-Paper

export EIWAM_MANIFEST=manifests/robochallenge_arx5_eiwam_v1.json
export EIWAM_RESULT_DIR=results/phase54_eiwam_arx5_all_tasks_firststep_s6000
export EIWAM_STRICT_MAX_WINDOWS=8192
export EIWAM_SELECTION_SCHEMA=sparseroute-wam.ei-arx5-full-strict-selection.v1

exec bash scripts/run_phase54_eiwam_fastlane_posteval.sh
