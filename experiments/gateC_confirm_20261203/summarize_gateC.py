"""
Gate C Automated Reconciler & Paper-Grade Table Generator.
Verifies:
  1. Every expected (arm, block_id, condition, verifier_track) JSON exists and has EXACT expected row counts
     and pos_list membership (100 for eval_core; reads frozen `expected_imprint_cohort.json` for nested/full Imprint).
  2. Zero accounting mismatches across all 4 verdict buckets (Watermarked + Forged + Unverified + Unwatermarked == N).
  3. Exact breakdown by:
     - Dataset (COCO vs SDP)
     - Key Block (all 5 independent secret keys, individual block rates + mean +- std across blocks)
     - Operating Point (cal50 frozen 94% primary, 90% secondary, Tripwire native aux 99.5%, Registry off-diag q99/q999)
     - Verifier Track (Plain DDIM50 vs matched VAE100+DDIM50 on Clean, JPEG25, Blur3, Regen06, Reprompt, ScrubMag, Reflect05, Imprint)
     - Scorer (Primary S_asym / Eq.3 LLR vs paired S_sym hard Hamming ablation)
     - Aggregate robustness suites: published Tripwire-5 vs historical Dist9
  4. Prespecified Paired Primary Endpoint Test (joined STRICTLY by `(block_id, source_uid)` — NEVER by array order!):
     - Primary: AdjSwap-64 vs Tripwire-WM Appendix D (DINOv2+SemBind_128) on 150-update Same-Prompt Sibling Imprint
       at cal50 94% target on VAE100+DDIM50, with clean-acceptance noninferiority bound clearing -5 pp.
     - Paired secondary/sensitivity contrasts (Plain DDIM50, 151-update, Cross-COCO Imprint, FarSwap, DCT-128).
"""
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

TRIPWIRE_5 = ["jpeg70", "blur3", "noise001", "median7", "resize05"]
DIST_9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]
VAE100_CORE_CONDS = ["clean", "jpeg25", "blur3", "regen_s06", "reprompt_sd21", "scrub_mag", "reflect05"]
VAE100_ARMS = {"adjswap_tail_1024_64", "dct_tail_r24_2048_128", "tripwire_appD_dinov2_128"}
VERDICTS = ("Watermarked", "Forged", "Unverified", "Unwatermarked")
IMPRINT_ALL_POS = list(range(20))
IMPRINT_NESTED_POS = [0, 1, 2, 3, 10, 11, 12, 13]
HEADLINE_IMPRINT_ARMS = {"adjswap_tail_1024_64", "tripwire_appD_dinov2_128"}


def _sha256_file(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def paired_diff_bootstrap_ci(
    a_bin: np.ndarray,
    b_bin: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261203,
) -> Dict[str, Any]:
    """Paired prompt-level difference (a - b) with percentile 95% CI, McNemar counts, and all 5 block diffs."""
    a = np.asarray(a_bin, dtype=np.float64)
    b = np.asarray(b_bin, dtype=np.float64)
    blks = np.asarray(block_ids, dtype=np.int64)
    assert len(a) == len(b) == len(blks) and len(a) > 0
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = diff[idx].mean(axis=1)
    by_block = {}
    for bid in range(5):
        m = blks == bid
        if np.any(m):
            by_block[str(bid)] = {
                "n": int(m.sum()),
                "mean_a": float(a[m].mean()),
                "mean_b": float(b[m].mean()),
                "diff_a_minus_b": float(diff[m].mean()),
                "a1_b0": int(np.sum((a[m] == 1) & (b[m] == 0))),
                "a0_b1": int(np.sum((a[m] == 0) & (b[m] == 1))),
            }
    return {
        "n": int(len(a)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_a_minus_b": float(diff.mean()),
        "ci95_lo": float(np.quantile(boots, 0.025)),
        "ci95_hi": float(np.quantile(boots, 0.975)),
        "a1_b0": int(np.sum((a == 1) & (b == 0))),
        "a0_b1": int(np.sum((a == 0) & (b == 1))),
        "by_block": by_block,
    }


def join_paired_rows(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    expected_n: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Join two condition row lists STRICTLY by (block_id, source_uid) — never by raw array order!"""
    map_a = {(int(r["block_id"]), str(r["source_uid"])): r for r in rows_a}
    map_b = {(int(r["block_id"]), str(r["source_uid"])): r for r in rows_b}
    assert len(map_a) == len(rows_a), "Duplicate (block_id, source_uid) in rows_a!"
    assert len(map_b) == len(rows_b), "Duplicate (block_id, source_uid) in rows_b!"
    shared = sorted(
        set(map_a.keys()) & set(map_b.keys()),
        key=lambda k: (k[0], int(map_a[k]["pos"]), k[1]),
    )
    if expected_n is not None:
        assert len(shared) == expected_n, f"Paired join count mismatch: got {len(shared)}, expected {expected_n}"
    else:
        assert len(shared) == min(len(map_a), len(map_b)), (
            f"Incomplete paired overlap: shared={len(shared)}, len_a={len(map_a)}, len_b={len(map_b)}"
        )
    for k in shared:
        assert int(map_a[k]["pos"]) == int(map_b[k]["pos"]), f"Pos mismatch on {k}"
        assert str(map_a[k]["dataset"]) == str(map_b[k]["dataset"]), f"Dataset mismatch on {k}"
    return [map_a[k] for k in shared], [map_b[k] for k in shared]


def load_confirm_condition(
    cnf_dir: Path,
    arm: str,
    subdir: str,
    cond: str,
    track: str,
    expected_pos: List[int],
    expected_cal_sha: Optional[str] = None,
    expected_man_sha: Optional[str] = None,
    expected_uids_by_block: Optional[Dict[int, Dict[int, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    rows = []
    missing = []
    prov_errors = []
    exp_n = len(expected_pos)
    for bid in range(5):
        p = cnf_dir / f"block_{bid}/arms/{arm}/{subdir}/{cond}__{track}.json"
        if not p.exists():
            missing.append(str(p))
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        rlist = obj.get("rows", [])
        if obj.get("n_rows") != exp_n or len(rlist) != exp_n:
            missing.append(f"{p} (rows={obj.get('n_rows')}, expected={exp_n})")
            continue
        got_pos = [int(r["pos"]) for r in rlist]
        if got_pos != expected_pos:
            missing.append(f"{p} (pos_mismatch={got_pos} vs {expected_pos})")
            continue
        prov = obj.get("provenance", {})
        if expected_cal_sha and prov.get("cal_sha256") != expected_cal_sha:
            prov_errors.append(f"{p}: cal_sha256 mismatch")
        if expected_man_sha and prov.get("manifest_sha256") != expected_man_sha:
            prov_errors.append(f"{p}: manifest_sha256 mismatch")
        if expected_uids_by_block and bid in expected_uids_by_block:
            for r in rlist:
                exp_u = expected_uids_by_block[bid].get(int(r["pos"]))
                if exp_u and str(r.get("source_uid")) != exp_u:
                    prov_errors.append(f"{p}: pos={r['pos']} source_uid={r.get('source_uid')} != {exp_u}")
        rows.extend(rlist)
    return rows, missing, prov_errors


def summarize_rows(rows: List[Dict[str, Any]], field: str = "verdicts_primary", op: str = "t94") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    cnt = {v: 0 for v in VERDICTS}
    by_ds = {"COCO": {v: 0 for v in VERDICTS}, "SDP": {v: 0 for v in VERDICTS}}
    by_blk = {b: {v: 0 for v in VERDICTS} for b in range(5)}
    veto_cnt = 0
    z1_vals = []
    idx_ex = idx_wr = prc_ex = slot_ex = ecc_ex = ecc_wr = sign_det = 0

    for r in rows:
        vd = r.get(field, {}).get(op)
        if vd not in cnt:
            continue
        cnt[vd] += 1
        ds = r.get("dataset", "UNK")
        if ds in by_ds:
            by_ds[ds][vd] += 1
        bid = int(r.get("block_id", -1))
        if bid in by_blk:
            by_blk[bid][vd] += 1
        if r.get("veto_triggered"):
            veto_cnt += 1
        if r.get("Z1_all") is not None:
            z1_vals.append(float(r["Z1_all"]))
        if r.get("sign_detected"):
            sign_det += 1
        if r.get("exact_idx"):
            idx_ex += 1
        if r.get("wrong_idx"):
            idx_wr += 1
        if r.get("prc_word_exact"):
            prc_ex += 1
        if r.get("slot_sync_exact"):
            slot_ex += 1
        if r.get("ecc_exact"):
            ecc_ex += 1
        if r.get("ecc_wrong"):
            ecc_wr += 1

    total_v = sum(cnt.values())
    assert total_v == n, f"Accounting mismatch: sum(verdicts)={total_v} != n={n}"

    blk_wm_rates, blk_fg_rates = [], []
    by_blk_summary = {}
    for b in range(5):
        nb = sum(by_blk[b].values())
        if nb > 0:
            wmr = by_blk[b]["Watermarked"] / nb
            fgr = by_blk[b]["Forged"] / nb
            blk_wm_rates.append(wmr)
            blk_fg_rates.append(fgr)
            by_blk_summary[str(b)] = {
                "n": nb,
                "verdicts": by_blk[b],
                "accept_rate": wmr,
                "alert_rate": fgr,
            }

    return {
        "n": n,
        "sign_det": sign_det,
        "idx_exact": idx_ex,
        "idx_wrong": idx_wr,
        "prc_word_exact": prc_ex,
        "slot_sync_exact": slot_ex,
        "ecc_exact": ecc_ex,
        "ecc_wrong": ecc_wr,
        "veto_count": veto_cnt,
        "Z1_min": float(min(z1_vals)) if z1_vals else None,
        "Z1_mean": float(np.mean(z1_vals)) if z1_vals else None,
        "verdicts": cnt,
        "accept_rate": cnt["Watermarked"] / n,
        "alert_rate": cnt["Forged"] / n,
        "block_accept_mean": float(np.mean(blk_wm_rates)) if blk_wm_rates else None,
        "block_accept_std": float(np.std(blk_wm_rates, ddof=1)) if len(blk_wm_rates) > 1 else 0.0,
        "block_alert_mean": float(np.mean(blk_fg_rates)) if blk_fg_rates else None,
        "block_alert_std": float(np.std(blk_fg_rates, ddof=1)) if len(blk_fg_rates) > 1 else 0.0,
        "by_dataset": by_ds,
        "by_block": by_blk_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-require-sd15", action="store_true", help="Allow missing reprompt_sd15 only if SD1.5 was unavailable")
    args = ap.parse_args()

    cnf_dir = args.c1_dir / "confirm100"
    cal_p = args.c1_dir / "cal50_frozen_thresholds.json"
    assert cal_p.exists(), f"Missing frozen calibration file: {cal_p}"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal_sha = _sha256_file(cal_p)
    man_sha = cal.get("manifest_sha256")
    arms = list(cal.get("arms", {}).keys())

    cohort_p = cnf_dir / "expected_imprint_cohort.json"
    assert cohort_p.exists(), f"Missing required frozen cohort manifest: {cohort_p} (refusing inferred fallback!)"
    cohort_manifest = json.loads(cohort_p.read_text(encoding="utf-8"))
    assert cohort_manifest.get("cal_sha256") == cal_sha, "Cohort manifest cal_sha256 mismatch!"
    assert cohort_manifest.get("manifest_sha256") == man_sha, "Cohort manifest manifest_sha256 mismatch!"

    # Build expected (block_id, pos) -> source_uid lookup from prep_meta.json (verified identical across arms!)
    expected_uids_by_block: Dict[int, Dict[int, str]] = {}
    for bid in range(5):
        ref_arm = arms[0]
        mp = cnf_dir / f"block_{bid}/arms/{ref_arm}/prep_meta.json"
        if mp.exists():
            pm = json.loads(mp.read_text(encoding="utf-8"))
            expected_uids_by_block[bid] = {int(r["pos"]): str(r["source_uid"]) for r in pm["rows"]}

    report = {
        "cohort_manifest": cohort_manifest,
        "cal_sha256": cal_sha,
        "manifest_sha256": man_sha,
        "arms": {},
        "missing_files": [],
        "provenance_errors": [],
        "paired_tests": {},
        "primary_endpoint_decision": {},
    }
    all_rows_cache = {}

    for arm in arms:
        arm_out = {
            "prep_summary": {},
            "core_plain_t94": {},
            "core_plain_t90": {},
            "core_vae100_t94": {},
            "core_vae100_t90": {},
            "core_sym_t94": {},
            "aggregates": {},
            "imprint_plain_t94": {},
            "imprint_plain_t90": {},
            "imprint_vae100_t94": {},
            "imprint_vae100_t90": {},
            "imprint_sym_t94": {},
        }
        # Aggregate prep metrics (energy, Haar-LL, LPIPS, SSCD)
        prep_rows = []
        for bid in range(5):
            mp = cnf_dir / f"block_{bid}/arms/{arm}/prep_meta.json"
            if mp.exists():
                prep_rows.extend(json.loads(mp.read_text(encoding="utf-8"))["rows"])
            else:
                report["missing_files"].append(str(mp))
        if prep_rows:
            arm_out["prep_summary"] = {
                "n": len(prep_rows),
                "cos_z_mean": float(np.mean([r["cos_z"] for r in prep_rows])),
                "energy_l2_sq_mean": float(np.mean([r["energy_l2_sq"] for r in prep_rows])),
                "energy_l2_sq_std": float(np.std([r["energy_l2_sq"] for r in prep_rows])),
                "ll_leak_frac_mean": float(np.mean([r["ll_leak_frac"] for r in prep_rows])),
                "lpips_p12_mean": float(np.mean([r["lpips_p12"] for r in prep_rows])),
                "sscd_p12_mean": float(np.mean([r["sscd_p12"] for r in prep_rows])),
                "fallback_count": sum(r.get("fallback", False) for r in prep_rows),
            }

        is_native = arm.startswith("native_gspp")
        is_vae100 = arm in VAE100_ARMS
        p_field = "verdicts_registry" if is_native else "verdicts_primary"
        op94 = "reg_q99" if is_native else "t94"
        op90 = "reg_q999" if is_native else "t90"

        for cond in ["clean"] + DIST_9 + ["vae_rt", "regen_s06", "reprompt_sd21", "reprompt_sd15", "scrub_mag", "scrub_q25", "reflect05"]:
            rows, miss, perr = load_confirm_condition(
                cnf_dir, arm, "eval_core", cond, "plain_ddim50", IMPRINT_ALL_POS,
                expected_cal_sha=cal_sha, expected_man_sha=man_sha, expected_uids_by_block=expected_uids_by_block,
            )
            report["provenance_errors"].extend(perr)
            if rows and len(rows) == 100 and not miss:
                all_rows_cache[(arm, cond, "plain_ddim50")] = rows
                arm_out["core_plain_t94"][cond] = summarize_rows(rows, p_field, op94)
                arm_out["core_plain_t90"][cond] = summarize_rows(rows, p_field, op90)
                if not is_native:
                    arm_out["core_sym_t94"][cond] = summarize_rows(rows, "verdicts_sym", "t94")
            elif not (cond == "reprompt_sd15" and args.no_require_sd15):
                report["missing_files"].extend(miss)

            if is_vae100 and cond in VAE100_CORE_CONDS:
                vrows, vmiss, vperr = load_confirm_condition(
                    cnf_dir, arm, "eval_core", cond, "vae100_ddim50", IMPRINT_ALL_POS,
                    expected_cal_sha=cal_sha, expected_man_sha=man_sha, expected_uids_by_block=expected_uids_by_block,
                )
                report["provenance_errors"].extend(vperr)
                if vrows and len(vrows) == 100 and not vmiss:
                    all_rows_cache[(arm, cond, "vae100_ddim50")] = vrows
                    arm_out["core_vae100_t94"][cond] = summarize_rows(vrows, p_field, op94)
                    arm_out["core_vae100_t90"][cond] = summarize_rows(vrows, p_field, op90)
                else:
                    report["missing_files"].extend(vmiss)

        # Published Tripwire-5 & historical Dist9 aggregates
        if all(c in arm_out["core_plain_t94"] for c in TRIPWIRE_5):
            arm_out["aggregates"]["tripwire5_plain_t94_accept"] = float(
                np.mean([arm_out["core_plain_t94"][c]["accept_rate"] for c in TRIPWIRE_5])
            )
            if not is_native:
                arm_out["aggregates"]["tripwire5_sym_t94_accept"] = float(
                    np.mean([arm_out["core_sym_t94"][c]["accept_rate"] for c in TRIPWIRE_5])
                )
        if all(c in arm_out["core_plain_t94"] for c in DIST_9):
            arm_out["aggregates"]["dist9_plain_t94_accept"] = float(
                np.mean([arm_out["core_plain_t94"][c]["accept_rate"] for c in DIST_9])
            )
            if not is_native:
                arm_out["aggregates"]["dist9_sym_t94_accept"] = float(
                    np.mean([arm_out["core_sym_t94"][c]["accept_rate"] for c in DIST_9])
                )

        if arm in cohort_manifest["arms"]:
            imp_pos = list(cohort_manifest["arms"][arm]["pos_list"])
            exp_imp_total = 5 * len(imp_pos)
            for cond in ["sibling_imprint_s150", "sibling_imprint_s151", "cross_imprint_s150", "cross_imprint_s151"]:
                tracks_scheduled = [("plain_ddim50", "imprint_plain_t94", "imprint_plain_t90")]
                if is_vae100 and cond.endswith("_s150"):
                    tracks_scheduled.append(("vae100_ddim50", "imprint_vae100_t94", "imprint_vae100_t90"))
                for track, b94, b90 in tracks_scheduled:
                    rows, imiss, iperr = load_confirm_condition(
                        cnf_dir, arm, "imprint_live", cond, track, imp_pos,
                        expected_cal_sha=cal_sha, expected_man_sha=man_sha, expected_uids_by_block=expected_uids_by_block,
                    )
                    report["provenance_errors"].extend(iperr)
                    if rows and len(rows) == exp_imp_total and not imiss:
                        all_rows_cache[(arm, cond, track)] = rows
                        arm_out[b94][cond] = summarize_rows(rows, p_field, op94)
                        arm_out[b90][cond] = summarize_rows(rows, p_field, op90)
                        if track == "plain_ddim50" and not is_native:
                            arm_out["imprint_sym_t94"][cond] = summarize_rows(rows, "verdicts_sym", "t94")
                    else:
                        report["missing_files"].extend(imiss)

        report["arms"][arm] = arm_out

    # Prespecified paired tests (STRICTLY joined by (block_id, source_uid)!)
    paired_specs = [
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "clean", "vae100_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "clean", "plain_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "sibling_imprint_s150", "vae100_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "sibling_imprint_s150", "plain_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "sibling_imprint_s151", "plain_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "cross_imprint_s150", "vae100_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128", "cross_imprint_s150", "plain_ddim50"),
        ("adjswap_tail_1024_64", "farswap_tail_1024_64", "clean", "plain_ddim50"),
        ("adjswap_tail_1024_64", "farswap_tail_1024_64", "sibling_imprint_s150", "plain_ddim50"),
        ("dct_tail_r24_2048_128", "tripwire_appD_dinov2_128", "sibling_imprint_s150", "vae100_ddim50"),
        ("dct_tail_r24_2048_128", "tripwire_appD_dinov2_128", "sibling_imprint_s150", "plain_ddim50"),
        ("adjswap_tail_1024_64", "tripwire_full_sscd_128", "sibling_imprint_s150", "plain_ddim50"),
    ]
    for a_arm, b_arm, cond, track in paired_specs:
        ra_raw = all_rows_cache.get((a_arm, cond, track))
        rb_raw = all_rows_cache.get((b_arm, cond, track))
        if ra_raw and rb_raw:
            ra, rb = join_paired_rows(ra_raw, rb_raw)
            a_wm = np.array([1 if r["verdicts_primary"]["t94"] == "Watermarked" else 0 for r in ra])
            b_wm = np.array([1 if r["verdicts_primary"]["t94"] == "Watermarked" else 0 for r in rb])
            blks = np.array([int(r["block_id"]) for r in ra])
            res_p = paired_diff_bootstrap_ci(a_wm, b_wm, blks)
            # Also report dataset strata (COCO vs SDP) on the paired join
            ds_arr = np.array([str(r["dataset"]) for r in ra])
            res_p["by_dataset"] = {}
            for ds in ("COCO", "SDP"):
                m = ds_arr == ds
                if np.any(m):
                    res_p["by_dataset"][ds] = {
                        "n": int(m.sum()),
                        "mean_a": float(a_wm[m].mean()),
                        "mean_b": float(b_wm[m].mean()),
                        "diff_a_minus_b": float((a_wm[m] - b_wm[m]).mean()),
                    }
            report["paired_tests"][f"{a_arm}__vs__{b_arm}__{cond}__{track}"] = res_p

    # Explicit prespecified primary endpoint decision summary (Codex Round-4 lock)
    k_sib = "adjswap_tail_1024_64__vs__tripwire_appD_dinov2_128__sibling_imprint_s150__vae100_ddim50"
    k_cln_v = "adjswap_tail_1024_64__vs__tripwire_appD_dinov2_128__clean__vae100_ddim50"
    k_cln_p = "adjswap_tail_1024_64__vs__tripwire_appD_dinov2_128__clean__plain_ddim50"
    if k_sib in report["paired_tests"] and k_cln_v in report["paired_tests"]:
        t_sib = report["paired_tests"][k_sib]
        t_cln_v = report["paired_tests"][k_cln_v]
        t_cln_p = report["paired_tests"].get(k_cln_p)
        report["primary_endpoint_decision"] = {
            "primary_contrast": k_sib,
            "sibling_accept_adjswap": t_sib["mean_a"],
            "sibling_accept_tripwire_appD": t_sib["mean_b"],
            "sibling_diff_adjswap_minus_appD": t_sib["diff_a_minus_b"],
            "sibling_diff_ci95": [t_sib["ci95_lo"], t_sib["ci95_hi"]],
            "sibling_superiority_pass": bool(t_sib["ci95_hi"] < 0.0),
            "clean_vae100_diff": t_cln_v["diff_a_minus_b"],
            "clean_vae100_ci95": [t_cln_v["ci95_lo"], t_cln_v["ci95_hi"]],
            "clean_vae100_noninferiority_minus5pp_pass": bool(t_cln_v["ci95_lo"] > -0.05),
            "clean_plain_diff": None if not t_cln_p else t_cln_p["diff_a_minus_b"],
            "clean_plain_ci95": None if not t_cln_p else [t_cln_p["ci95_lo"], t_cln_p["ci95_hi"]],
            "clean_plain_noninferiority_minus5pp_pass": None if not t_cln_p else bool(t_cln_p["ci95_lo"] > -0.05),
            "expected_row_audit_clean": len(report["missing_files"]) == 0,
            "provenance_audit_clean": len(report["provenance_errors"]) == 0,
            "all_gates_clean": len(report["missing_files"]) == 0 and len(report["provenance_errors"]) == 0,
        }

    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved reconciled Gate C report to {args.out} "
        f"(arms={len(report['arms'])}, paired_tests={len(report['paired_tests'])}, "
        f"missing={len(report['missing_files'])}, prov_errors={len(report['provenance_errors'])})"
    )


if __name__ == "__main__":
    main()
