#!/usr/bin/env bash
set -euo pipefail
cd /data/liyanlei/watermark2_exp/gateC

export CUDA_VISIBLE_DEVICES=GPU-71ab6141-d73f-bb46-c691-043588feffa4
export PYTHONDONTWRITEBYTECODE=1
PY=/data/liyanlei/envs/stego_attack/bin/python

test -f logs/GPU2_EVAL_DONE
test -f logs/GPU3_EVAL_DONE
exec 9>logs/gpu0_pipeline.lock
flock -n 9
if [[ -f logs/GPU0_ALL_DONE ]]; then exit 0; fi

echo "[GPU0] DCT-Shell-128 blocks 0–4 $(date -Is)"
"$PY" -u stageC1_confirm100_runner.py --gpu-slot 0 run_confirm_imprint \
    --arms dct_tail_r24_2048_128 --bs 4 --blocks 0,1,2,3,4 --strata sibling_imprint,cross_imprint

echo "[GPU0] Full Tripwire blocks 0–1 $(date -Is)"
"$PY" -u stageC1_confirm100_runner.py --gpu-slot 0 run_confirm_imprint \
    --arms tripwire_full_sscd_128 --bs 4 --blocks 0,1 --strata sibling_imprint,cross_imprint
touch logs/GPU0_ALL_DONE
