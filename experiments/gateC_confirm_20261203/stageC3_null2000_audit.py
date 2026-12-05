"""
Stage C3: Disjoint Null-2000 Real COCO RGB False-Positive Audit
(Spatial & DCT Blind GS++ across all 5 saved Confirmation Keys).

Host-portable: binds exact NVIDIA UUID BEFORE CUDA init (`196` GPU 0 or `249` GPUs 5/7).
Design guarantees:
  - Uses the 2,000 deduplicated real MS-COCO val2017 photos in `gateC_manifest_v1.json` (`null_2000_disjoint`),
    strictly disjoint from dev50/cal50/confirm100 prompts, cross_covers_200, null_core_200, and historical null_2000.
  - STRICTLY requires the exact saved Stage C1 confirmation keys (`confirm_block_{0..4}.pkl`); REFUSES to create missing keys!
  - Runs complete RGB -> plain 50-step DDIM inversion -> Blind GS++ decode across ALL 5 confirmation keys
    in BOTH Spatial and orthonormal 2D-DCT carriers.
  - Reports BOTH:
      1. Gate C raw-match point (`gs_raw_match >= 4312 / 8192`), with full downstream blind verification
         (separating sign hits, `Watermarked` accepts, and `Forged`/`Unverified` alerts!)
      2. Native GS majority-vote point (`BA > 181/256`, i.e., `gs_maj_match >= 182`)
    for per-key, 5-key per-carrier union, AND **photo-level union across BOTH Spatial & DCT carriers**.
  - Explicitly distinguishes the audited empirical photo-level 95% Clopper-Pearson upper bound
    (0/2000 -> 0.1497%) from the ideal i.i.d. binomial bit tail (9.54e-7).
"""
import os
import sys
import json
import time
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List

from gateC_core import (
    bind_authorized_gpu,
    get_host_paths,
    latent_to_dct,
    verify_sample_blind,
)
from stageC1_confirm100_runner import (
    GATEC_ROOT,
    OUT_C1,
    MANIFEST_PATH,
    CORE_ARMS,
    make_channel_c1,
    load_frozen_manifest_and_projs,
    load_existing_key,
    key_file_path,
    sha256_file,
    extract_frozen_thresholds,
    ModelSuite,
)

_HP = get_host_paths()
OUT_C3 = GATEC_ROOT / "stageC3_null2000"


def clopper_pearson_upper_95(k: int, n: int) -> float:
    from scipy.stats import beta
    if k >= n:
        return 1.0
    return float(beta.ppf(0.95, k + 1, n - k))


def load_verified_null2000_rows(manifest: Dict[str, Any], n_nulls: int, verify_sha256: bool = True) -> List[Dict[str, Any]]:
    host = str(_HP["host"])
    if host == "249":
        p249 = _HP["null2000"]
        assert p249.exists(), f"Missing 249 null2000 path manifest: {p249}"
        raw_rows = json.loads(p249.read_text(encoding="utf-8"))
        rows = []
        for item in raw_rows:
            rows.append({
                "source_id": str(item.get("source_id", item.get("image_id", item.get("file_name")))),
                "path": str(item["path"]),
                "file_sha256": item.get("file_sha256"),
            })
    else:
        null_dir = Path("/data/liyanlei/watermark2_exp/gateC_assets/null_2000_disjoint")
        assert null_dir.exists(), f"Missing 196 null_2000_disjoint image dir: {null_dir}"
        rows = []
        for item in manifest["null_2000_disjoint"]:
            bn = item.get("file_name") or os.path.basename(item["path"])
            rows.append({
                "source_id": str(item.get("source_id", item.get("image_id", bn))),
                "path": str(null_dir / bn),
                "file_sha256": item.get("file_sha256"),
            })
    assert len(rows) >= n_nulls, f"Expected >= {n_nulls} disjoint null rows, found {len(rows)}"
    rows = rows[:n_nulls]
    uids = [r["source_id"] for r in rows]
    assert len(set(uids)) == len(uids), "Duplicate source_id/image_id found in null_2000_disjoint!"
    missing = [r["path"] for r in rows if not Path(r["path"]).exists()]
    assert not missing, f"Missing {len(missing)} null_2000 images (first: {missing[0]})"
    if verify_sha256:
        for r in rows:
            assert r.get("file_sha256"), f"Missing required file_sha256 digest for {r['path']} (refusing silent skip)!"
            got = sha256_file(Path(r["path"]))
            assert got == r["file_sha256"], f"SHA-256 mismatch on {r['path']}: {got} != {r['file_sha256']}"
    return rows


def run_null2000_audit(n_nulls: int = 2000, bs: int = 16):
    import numpy as np
    from PIL import Image

    OUT_C3.mkdir(parents=True, exist_ok=True)
    manifest, _, Q64, Q128 = load_frozen_manifest_and_projs()
    null_rows = load_verified_null2000_rows(manifest, n_nulls)
    N = len(null_rows)

    # STRICTLY load exact saved Stage C1 confirmation keys (never fabricate missing keys!)
    keys = [load_existing_key(f"confirm_block_{b}") for b in range(5)]
    key_digests = {f"confirm_block_{b}": sha256_file(key_file_path(f"confirm_block_{b}")) for b in range(5)}

    cal_p = OUT_C1 / "cal50_frozen_thresholds.json"
    assert cal_p.exists(), f"Missing frozen Stage C1 calibration thresholds: {cal_p}"
    cal_json = json.loads(cal_p.read_text(encoding="utf-8"))
    ch_sp = make_channel_c1("adjswap_tail_1024_64")
    ch_dct = make_channel_c1("dct_tail_r24_2048_128")
    th_p_sp, th_s_sp, _ = extract_frozen_thresholds(cal_json, "adjswap_tail_1024_64", "plain_ddim50")
    th_p_dct, th_s_dct, _ = extract_frozen_thresholds(cal_json, "dct_tail_r24_2048_128", "plain_ddim50")

    ms = ModelSuite(load_dinov2=False, load_lpips=False)

    t0 = time.perf_counter()
    # Gate C raw-match point (>= 4312 / 8192)
    per_key_sp = [0] * 5
    per_key_dct = [0] * 5
    per_key_sp_accepts = [0] * 5
    per_key_sp_alerts = [0] * 5
    per_key_dct_accepts = [0] * 5
    per_key_dct_alerts = [0] * 5
    union_sp = 0
    union_dct = 0
    union_both = 0
    union_both_accepts = 0
    union_both_alerts = 0
    max_raw_sp = [0] * 5
    max_raw_dct = [0] * 5

    # Native GS majority-vote point (BA > 181/256, i.e., gs_maj_match >= 182)
    per_key_sp_ba181 = [0] * 5
    per_key_dct_ba181 = [0] * 5
    union_sp_ba181 = 0
    union_dct_ba181 = 0
    union_both_ba181 = 0
    max_maj_sp = [0] * 5
    max_maj_dct = [0] * 5

    hits = []
    ba181_hits = []

    print(
        f"=== [Stage C3 Null-2000 Audit | HOST={_HP['host']}] Running {N} disjoint real COCO photos x 5 saved keys x (Spatial + DCT) ===",
        flush=True,
    )
    for start in range(0, N, 50):
        end = min(N, start + 50)
        pils = [Image.open(null_rows[i]["path"]).convert("RGB") for i in range(start, end)]
        z_hats = ms.invert_plain_ddim(pils, bs=bs)
        q_embs = None  # Lazy SSCD encode ONLY if a sign hit occurs!
        for local_k in range(end - start):
            i = start + local_k
            z_sp = z_hats[local_k].reshape(-1).astype(np.float64)
            z_dct = latent_to_dct(z_hats[local_k])
            hit_sp = False
            hit_dct = False
            acc_any = False
            alert_any = False
            hit_sp_ba = False
            hit_dct_ba = False

            for b, gspp in enumerate(keys):
                d_sp = gspp.decode_blind(z_sp)
                rm_sp = int(d_sp["gs_raw_match"])
                mm_sp = int(d_sp["gs_maj_match"])
                if rm_sp > max_raw_sp[b]:
                    max_raw_sp[b] = rm_sp
                if mm_sp > max_maj_sp[b]:
                    max_maj_sp[b] = mm_sp
                if mm_sp > 181:
                    per_key_sp_ba181[b] += 1
                    hit_sp_ba = True
                    ba181_hits.append({"null_idx": i, "source_id": null_rows[i]["source_id"], "carrier": "spatial", "key_block": b, "gs_maj": mm_sp, "gs_raw": rm_sp})
                if d_sp["detected"]:
                    per_key_sp[b] += 1
                    hit_sp = True
                    if q_embs is None:
                        q_embs = ms.encode_sscd(pils)
                    v = verify_sample_blind(
                        z_hats[local_k], gspp, ch_sp, is_dct_carrier=False, hash_mode="sscd",
                        query_emb=q_embs[local_k], Q_proj=Q64,
                        veto_before_ecc=True, ref_z1_th=5.0, ref_torig_th=2.0,
                        thresholds_primary=th_p_sp, thresholds_sym=th_s_sp,
                    )
                    vd94 = v["verdicts_primary"].get("t94", "Unverified")
                    if vd94 == "Watermarked":
                        per_key_sp_accepts[b] += 1
                        acc_any = True
                    elif vd94 in ("Forged", "Unverified"):
                        per_key_sp_alerts[b] += 1
                        alert_any = True
                    hits.append({
                        "null_idx": i, "source_id": null_rows[i]["source_id"],
                        "carrier": "spatial", "key_block": b, "gs_raw": rm_sp, "gs_maj": mm_sp,
                        "verdict_t94": vd94, "veto_triggered": v["veto_triggered"], "ecc_decoded": v["ecc_decoded"],
                    })

                d_dct = gspp.decode_blind(z_dct)
                rm_dct = int(d_dct["gs_raw_match"])
                mm_dct = int(d_dct["gs_maj_match"])
                if rm_dct > max_raw_dct[b]:
                    max_raw_dct[b] = rm_dct
                if mm_dct > max_maj_dct[b]:
                    max_maj_dct[b] = mm_dct
                if mm_dct > 181:
                    per_key_dct_ba181[b] += 1
                    hit_dct_ba = True
                    ba181_hits.append({"null_idx": i, "source_id": null_rows[i]["source_id"], "carrier": "dct", "key_block": b, "gs_maj": mm_dct, "gs_raw": rm_dct})
                if d_dct["detected"]:
                    per_key_dct[b] += 1
                    hit_dct = True
                    if q_embs is None:
                        q_embs = ms.encode_sscd(pils)
                    v = verify_sample_blind(
                        z_hats[local_k], gspp, ch_dct, is_dct_carrier=True, hash_mode="sscd",
                        query_emb=q_embs[local_k], Q_proj=Q128,
                        veto_before_ecc=True, ref_z1_th=5.0, ref_torig_th=2.0,
                        thresholds_primary=th_p_dct, thresholds_sym=th_s_dct,
                    )
                    vd94 = v["verdicts_primary"].get("t94", "Unverified")
                    if vd94 == "Watermarked":
                        per_key_dct_accepts[b] += 1
                        acc_any = True
                    elif vd94 in ("Forged", "Unverified"):
                        per_key_dct_alerts[b] += 1
                        alert_any = True
                    hits.append({
                        "null_idx": i, "source_id": null_rows[i]["source_id"],
                        "carrier": "dct", "key_block": b, "gs_raw": rm_dct, "gs_maj": mm_dct,
                        "verdict_t94": vd94, "veto_triggered": v["veto_triggered"], "ecc_decoded": v["ecc_decoded"],
                    })

            if hit_sp:
                union_sp += 1
            if hit_dct:
                union_dct += 1
            if hit_sp or hit_dct:
                union_both += 1
            if acc_any:
                union_both_accepts += 1
            if alert_any:
                union_both_alerts += 1
            if hit_sp_ba:
                union_sp_ba181 += 1
            if hit_dct_ba:
                union_dct_ba181 += 1
            if hit_sp_ba or hit_dct_ba:
                union_both_ba181 += 1

        if end % 200 == 0 or end == N:
            print(
                f"  progress {end:4d}/{N} ({time.perf_counter()-t0:.1f}s) | "
                f"Spatial hits={per_key_sp} union={union_sp} max_raw={max_raw_sp} max_maj={max_maj_sp} | "
                f"DCT hits={per_key_dct} union={union_dct} max_raw={max_raw_dct} max_maj={max_maj_dct} | "
                f"BothUnion={union_both} (BA>181:{union_both_ba181})",
                flush=True,
            )

    summary = {
        "n_nulls": N,
        "host": str(_HP["host"]),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "cal_sha256": sha256_file(cal_p),
        "saved_confirmation_key_sha256": key_digests,
        "elapsed_sec": time.perf_counter() - t0,
        "gateC_raw_match_point": {
            "gs_raw_thresh": 4312,
            "ideal_iid_binomial_bit_tail": 9.5381e-7,
            "statistical_note": (
                "Ideal i.i.d. binomial tail (9.54e-7) applies to independent uniform bits; "
                "empirical real-photo RGB DDIM inversion is bounded by the one-sided 95% Clopper-Pearson upper bound "
                "(0/2000 -> 0.1497% for the audited photo-level event)."
            ),
            "spatial": {
                "per_key_sign_hits": per_key_sp,
                "per_key_accepts_t94": per_key_sp_accepts,
                "per_key_alerts_t94": per_key_sp_alerts,
                "per_key_95ub": [clopper_pearson_upper_95(h, N) for h in per_key_sp],
                "union_5keys_hits": union_sp,
                "union_5keys_95ub": clopper_pearson_upper_95(union_sp, N),
                "per_key_max_gs_raw": max_raw_sp,
            },
            "dct": {
                "per_key_sign_hits": per_key_dct,
                "per_key_accepts_t94": per_key_dct_accepts,
                "per_key_alerts_t94": per_key_dct_alerts,
                "per_key_95ub": [clopper_pearson_upper_95(h, N) for h in per_key_dct],
                "union_5keys_hits": union_dct,
                "union_5keys_95ub": clopper_pearson_upper_95(union_dct, N),
                "per_key_max_gs_raw": max_raw_dct,
            },
            "both_carriers_photo_union": {
                "union_5keys_both_carriers_sign_hits": union_both,
                "union_5keys_both_carriers_accepts_t94": union_both_accepts,
                "union_5keys_both_carriers_alerts_t94": union_both_alerts,
                "union_5keys_both_carriers_95ub": clopper_pearson_upper_95(union_both, N),
            },
        },
        "gspp_decoded_stream_majority_vote_ba181": {
            "gs_maj_rule": "BA > 181/256 (gs_maj_match >= 182) applied to the GS++-decoded 256-bit owner stream",
            "scope_note": "Diagnostic on the GS++-decoded stream (not a standalone native-GS baseline run).",
            "spatial": {
                "per_key_hits": per_key_sp_ba181,
                "union_5keys_hits": union_sp_ba181,
                "union_5keys_95ub": clopper_pearson_upper_95(union_sp_ba181, N),
                "per_key_max_gs_maj": max_maj_sp,
            },
            "dct": {
                "per_key_hits": per_key_dct_ba181,
                "union_5keys_hits": union_dct_ba181,
                "union_5keys_95ub": clopper_pearson_upper_95(union_dct_ba181, N),
                "per_key_max_gs_maj": max_maj_dct,
            },
            "both_carriers_photo_union": {
                "union_5keys_both_carriers_hits": union_both_ba181,
                "union_5keys_both_carriers_95ub": clopper_pearson_upper_95(union_both_ba181, N),
            },
        },
        "hit_records_raw4312": hits,
        "hit_records_ba181": ba181_hits,
    }
    out_p = OUT_C3 / "null2000_rgb_audit.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[2, 3, 5, 7])
    ap.add_argument("--n-nulls", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    dev_str = bind_authorized_gpu(args.gpu_slot)
    print(f"[HOST={_HP['host']} GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    run_null2000_audit(n_nulls=args.n_nulls, bs=args.bs)
