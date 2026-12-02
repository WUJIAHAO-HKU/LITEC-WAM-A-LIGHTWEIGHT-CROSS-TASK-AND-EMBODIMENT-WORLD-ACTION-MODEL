#!/usr/bin/env bash
set -euo pipefail
REAL='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot'
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$REAL/training"
"$PY" -m unittest test_so101_wam -q
exec "$PY" -u train_so101_wam.py --data "$REAL/data/trajectory_20260919_012544" --base /root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt --resume "$REAL/training/bottle_fit_20260919_v1/best_fullfit.pt" --output "$REAL/training/bottle_fit_20260919_v2" --screen-steps 0 --fit-steps 8000 --batch-size 96 --eval-every 500 --lr 0.0001 --endpoint-every 1 --endpoint-scale 10 --fp32
