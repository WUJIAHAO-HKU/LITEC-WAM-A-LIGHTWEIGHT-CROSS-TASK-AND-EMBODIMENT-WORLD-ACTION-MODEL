#!/usr/bin/env bash
set -euo pipefail

cd /root/blockdata/SparseRoute-WAM-Paper
REFERENCE=results/phase54_eiwam_arx5_all_tasks_firststep_s6000/strict_val_light_reference.json
while [[ ! -s "$REFERENCE" ]]; do
  sleep 10
done
exec /root/miniconda3/envs/libero/bin/python \
  scripts/finalize_full_canonical_bestfirst.py
