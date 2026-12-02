#!/usr/bin/env bash
set -euo pipefail

export EIWAM_SWEEP_MODE=full
exec bash /root/blockdata/SparseRoute-WAM-Paper/scripts/run_phase54_eiwam_fastlane_sweep_posteval.sh
