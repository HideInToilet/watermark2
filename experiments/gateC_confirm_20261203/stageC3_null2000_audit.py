"""
Stage C3: Disjoint Null-2000 Real COCO RGB False-Positive Audit (Spatial & DCT Blind GS++ across all 5 Confirmation Keys).
Executes on Server 196 physical GPU 0 ONLY, bound by NVIDIA UUID BEFORE CUDA init.

Design guarantees:
  - Uses the 2,000 deduplicated real MS-COCO val2017 photos in gateC_manifest_v1.json (`null_2000_disjoint`),
    strictly disjoint from dev50/cal50/confirm100 prompts, cross_covers_200, null_core_200, and historical null_2000.
  - Runs complete RGB -> plain 50-step DDIM inversion -> Blind GS++ decode across ALL 5 independent confirmation keys
    (both spatial and orthonormal 2D-DCT carriers!).
  - Reports per-key sign hits, accepts, alerts, AND union across all 5 keys, plus exact one-sided 95% Clopper-Pearson upper bound!
"""
import os
import sys
import json
import time
import math
import argparse
from pathlib import Path

from gateC_core import (
    bind_249_gpu,
    latent_to_dct,
)
from stageC1_confirm100_runner import (
    GATEC_ROOT,
    OUT_C1,
    load_frozen_manifest_and_projs,
    get_or_create_key,
    ModelSuite,
)

OUT_C3 = GATEC_ROOT / "stageC3_null2000"
NULL2000_249_PATH = GATEC_ROOT / "protocol/null_2000_disjoint_249.json"


def clopper_pearson_upper_95(k: int, n: int) -> float:
    from scipy.stats import beta
    if k >= n:
        return 1.0
    return float(beta.ppf(0.95, k + 1, n - k))


def run_null2000_audit(n_nulls: int = 2000, bs: int = 16):
    import numpy as np
    from PIL import Image

    OUT_C3.mkdir(parents=True, exist_ok=True)
    null_rows = json.loads(NULL2000_249_PATH.read_text(encoding="utf-8"))[:n_nulls]
    N = len(null_rows)
    assert N == n_nulls

    keys = [get_or_create_key(f"confirm_block_{b}") for b in range(5)]
    ms = ModelSuite(load_dinov2=False, load_lpips=False)

    t0 = time.perf_counter()
    per_key_sp = [0] * 5
    per_key_dct = [0] * 5
    union_sp = 0
    union_dct = 0
    max_raw_sp = [0] * 5
    max_raw_dct = [0] * 5
    hits = []

    print(f"=== [Stage C3 Null-2000 Audit] Running {N} disjoint real COCO photos x 5 keys x (Spatial + DCT) ===", flush=True)
    for start in range(0, N, 50):
        end = min(N, start + 50)
        pils = [Image.open(null_rows[i]["path"]).convert("RGB") for i in range(start, end)]
        z_hats = ms.invert_plain_ddim(pils, bs=bs)
        for local_k in range(end - start):
            i = start + local_k
            z_sp = z_hats[local_k].reshape(-1).astype(np.float64)
            z_dct = latent_to_dct(z_hats[local_k])
            hit_sp = False
            hit_dct = False
            for b, gspp in enumerate(keys):
                d_sp = gspp.decode_blind(z_sp)
                max_raw_sp[b] = max(max_raw_sp[b], int(d_sp["gs_raw_match"]))
                if d_sp["detected"]:
                    per_key_sp[b] += 1
                    hit_sp = True
                    hits.append({"null_idx": i, "source_id": null_rows[i]["source_id"], "carrier": "spatial", "key_block": b, "gs_raw": d_sp["gs_raw_match"]})
                d_dct = gspp.decode_blind(z_dct)
                max_raw_dct[b] = max(max_raw_dct[b], int(d_dct["gs_raw_match"]))
                if d_dct["detected"]:
                    per_key_dct[b] += 1
                    hit_dct = True
                    hits.append({"null_idx": i, "source_id": null_rows[i]["source_id"], "carrier": "dct", "key_block": b, "gs_raw": d_dct["gs_raw_match"]})
            if hit_sp:
                union_sp += 1
            if hit_dct:
                union_dct += 1
        if end % 200 == 0 or end == N:
            print(
                f"  progress {end:4d}/{N} ({time.perf_counter()-t0:.1f}s) | "
                f"Spatial per-key={per_key_sp} union={union_sp} max_raw={max_raw_sp} | "
                f"DCT per-key={per_key_dct} union={union_dct} max_raw={max_raw_dct}",
                flush=True,
            )

    summary = {
        "n_nulls": N,
        "elapsed_sec": time.perf_counter() - t0,
        "gs_raw_thresh": 4312,
        "ideal_binomial_tail": 9.5381e-7,
        "spatial": {
            "per_key_hits": per_key_sp,
            "per_key_95ub": [clopper_pearson_upper_95(h, N) for h in per_key_sp],
            "union_5keys_hits": union_sp,
            "union_5keys_95ub": clopper_pearson_upper_95(union_sp, N),
            "per_key_max_gs_raw": max_raw_sp,
        },
        "dct": {
            "per_key_hits": per_key_dct,
            "per_key_95ub": [clopper_pearson_upper_95(h, N) for h in per_key_dct],
            "union_5keys_hits": union_dct,
            "union_5keys_95ub": clopper_pearson_upper_95(union_dct, N),
            "per_key_max_gs_raw": max_raw_dct,
        },
        "hit_records": hits,
    }
    out_p = OUT_C3 / "null2000_rgb_audit.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[5, 7])
    ap.add_argument("--n-nulls", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    dev_str = bind_249_gpu(args.gpu_slot)
    print(f"[249 GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    run_null2000_audit(n_nulls=args.n_nulls, bs=args.bs)
