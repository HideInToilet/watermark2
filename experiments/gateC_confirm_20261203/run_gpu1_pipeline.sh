#!/usr/bin/env bash
set -euo pipefail
cd /data/liyanlei/watermark2_exp/gateC

export CUDA_VISIBLE_DEVICES=GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09
export PYTHONDONTWRITEBYTECODE=1
PY=/data/liyanlei/envs/stego_attack/bin/python

test -f logs/GPU2_EVAL_DONE
test -f logs/GPU3_EVAL_DONE
exec 9>logs/gpu1_pipeline.lock
flock -n 9
if [[ -f logs/GPU1_ALL_DONE ]]; then exit 0; fi

echo "[GPU1] FarSwap-64 blocks 0–4 $(date -Is)"
"$PY" -u stageC1_confirm100_runner.py --gpu-slot 1 run_confirm_imprint \
    --arms farswap_tail_1024_64 --bs 4 --blocks 0,1,2,3,4 --strata sibling_imprint,cross_imprint

echo "[GPU1] Full Tripwire blocks 2–4 $(date -Is)"
"$PY" -u stageC1_confirm100_runner.py --gpu-slot 1 run_confirm_imprint \
    --arms tripwire_full_sscd_128 --bs 4 --blocks 2,3,4 --strata sibling_imprint,cross_imprint
touch logs/GPU1_ALL_DONE
