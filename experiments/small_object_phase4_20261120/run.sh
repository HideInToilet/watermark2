#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project=/data0/liyanlei/watermark_research
python="$project/envs/semantic_forgery_py310/bin/python"
export HF_HOME="$project/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cmp sample_manifest.json images/manifest.json
(cd "$project" && sha256sum -c runs/local_semantics_phase3_20261120/model.sha256)
"$python" -B collect.py pilot
CUDA_VISIBLE_DEVICES='' "$python" -B analyze.py pilot
sha256sum selection.json thresholds.json protocol.md sample_manifest.json > pilot_freeze.sha256
if "$python" -c "import json,sys; sys.exit(0 if json.load(open('selection.json'))['advance'] else 1)"; then
    sha256sum -c pilot_freeze.sha256
    "$python" -B collect.py test
    CUDA_VISIBLE_DEVICES='' "$python" -B analyze.py test
    "$python" -B collect.py bench
fi
