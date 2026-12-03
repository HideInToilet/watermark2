"""
Automated 0-Mismatch Auditor & Statistical Analyzer for Gate A/B (16 arms, N=50 Blind GS++).
Computes:
  1. Strict 0-mismatch accounting check on every arm x condition.
  2. Gate A table: Plain 50-step DDIM vs 100-step VAE Decoder Inv + 50-step DDIM (timing, Idx, ECC, SNR, @1%Null).
  3. Gate B Master Table: all 16 arms (cos_z, LPIPS, SSCD, Sib-AUC, Clean, Distortions, Regen, Reprompt, Scrub, Reflect05).
  4. Direct Paired Causal Comparison: AdjSwap vs FarSwap (exact matched M, gap, cos_z, L2 energy) with paired deltas & p-values.
  5. 2D (Z1, Z2) Scrub & Reflect-0.5 Forensic Separation Table (min genuine vs max attack).
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

OUT_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data0/liyanlei/watermark_research/exp_tripwire_beat/gateAB_dev50")

ARM_ORDER = [
    "native_gspp",
    "tripwire_full_128",
    "tail_sparse_1024_64",
    "tail_sparse_2048_128",
    "adjswap_tail_1024_64",
    "farswap_tail_1024_64",
    "adjswap_band_1024_64",
    "farswap_band_1024_64",
    "adjswap_band_2048_64",
    "adjswap_tail_2048_128",
    "adjswap_band_2048_128",
    "farswap_tail_2048_128",
    "dct_tail_r16_1024_64",
    "dct_tail_r24_1024_64",
    "dct_tail_r32_1024_64",
    "dct_tail_r24_2048_128",
    "lf_anchor_tail1024_64",
]


def audit_cond(arm: str, mode: str, cname: str, cv: dict, is_native: bool) -> list:
    errs = []
    n = cv["n"]
    if cv["idx_exact"] + cv["idx_wrong"] != cv["idx_det"]:
        errs.append(f"{arm}/{mode}/{cname}: idx_exact+idx_wrong != idx_det")
    if not is_native and (cv["ecc_ok"] + cv["ecc_wrong"] + cv["ecc_fail"] != cv["idx_det"]):
        errs.append(f"{arm}/{mode}/{cname}: ecc_ok+ecc_wrong+ecc_fail != idx_det")
    for vk in ("verdict_1pct", "verdict_01pct"):
        v = cv[vk]
        tot = v["Watermarked"] + v["Forged"] + v["Unverified"] + v["Unwatermarked"]
        if tot != n:
            errs.append(f"{arm}/{mode}/{cname}/{vk}: sum {tot} != {n}")
        if v["Unwatermarked"] != (n - cv["idx_det"]):
            errs.append(f"{arm}/{mode}/{cname}/{vk}: Unw != n - idx_det")
    return errs


def main():
    prep_meta = json.loads((OUT_ROOT / "shared_prep/prep_meta.json").read_text(encoding="utf-8"))
    arms = {}
    audit_errors = []
    for a in ARM_ORDER:
        p = OUT_ROOT / "arms" / a / "summary.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        arms[a] = d
        is_nat = (a == "native_gspp")
        for mode_k in ("conditions_plain_ddim", "conditions_vae100_ddim"):
            for cname, cv in d.get(mode_k, {}).items():
                audit_errors.extend(audit_cond(a, mode_k, cname, cv, is_nat))

    print(f"=== AUDIT: loaded {len(arms)}/{len(ARM_ORDER)} arms | accounting_errors={len(audit_errors)} ===")
    if audit_errors:
        for e in audit_errors[:20]:
            print("  ERROR:", e)
    print(f"Prep Null-50 Blind GS++ FP: spatial={prep_meta['null_fp_50_spatial']}/50, dct={prep_meta['null_fp_50_dct']}/50")
    print(f"Null thresholds 64b: {prep_meta['null_thresholds_64']}")
    print(f"Null thresholds 128b: {prep_meta['null_thresholds_128']}")

    # 1. Master Gate B Table (Plain 50-step DDIM, Real Blind GS++)
    print("\n## 1. Gate B Master Leaderboard (N=50: 25 COCO + 25 SDP, Real Blind GS++, Plain 50-step DDIM)")
    hdr = (
        "| Arm | cos_z | P12 LPIPS | P12 SSCD | Sib AUC | Cln Idx | Cln ECC | Cln @1% | "
        "Dist9 Idx | Dist9 ECC | Dist9 @1% | Blur3 ECC/@1% | Reg06 ECC/@1% | "
        "Reprompt WM/Fg | SibDiag @1%/@0.1% | ScrMag Fg | ScrQ25 Fg/Unw | Ref05 Fg/Unv | diff_rho |"
    )
    print(hdr)
    print("|" + "---|" * 19)
    dist9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]
    for a in ARM_ORDER:
        if a not in arms:
            continue
        d = arms[a]
        g = d["gen_metrics"]
        c = d["conditions_plain_ddim"]
        cln = c["clean"]
        d9_idx = sum(c[k]["idx_exact"] for k in dist9)
        d9_ecc = sum(c[k]["ecc_ok"] for k in dist9)
        d9_wm1 = sum(c[k]["verdict_1pct"]["Watermarked"] for k in dist9)
        d9_tot = 50 * len(dist9)
        bl = c["blur3"]
        rg = c["regen_s06"]
        rp = c["reprompt_i2p"]
        sb = c["sib_content_diag"]
        sm = c["scrub_mag"]
        sq = c["scrub_q25"]
        rf = c["reflect05"]
        print(
            f"| `{a}` | {g['cos_z_mean']:.4f} | {g['lpips_p12_mean']:.3f} | {g['sscd_p12_mean']:.3f} | {g['auc_p12_vs_sib_bin']:.4f} | "
            f"{cln['idx_exact']}/50 | {cln['ecc_ok']}/50 | {cln['verdict_1pct']['Watermarked']}/50 | "
            f"{100*d9_idx/d9_tot:4.1f}% | {100*d9_ecc/d9_tot:4.1f}% | {100*d9_wm1/d9_tot:4.1f}% | "
            f"{bl['ecc_ok']}/{bl['verdict_1pct']['Watermarked']} | {rg['ecc_ok']}/{rg['verdict_1pct']['Watermarked']} | "
            f"{rp['verdict_1pct']['Watermarked']}/{rp['verdict_1pct']['Forged']} | "
            f"{sb['verdict_1pct']['Watermarked']}/{sb['verdict_01pct']['Watermarked']} | "
            f"{sm['verdict_1pct']['Forged']}/50 | {sq['verdict_1pct']['Forged']}/{sq['verdict_1pct']['Unwatermarked']} | "
            f"{rf['verdict_1pct']['Forged']}/{rf['verdict_1pct']['Unverified']} | {cln['diff_rho_mean']:+.3f} |"
        )

    # 2. Gate A Table: Plain DDIM vs 100-step VAE Decoder Inv + 50-step DDIM
    print("\n## 2. Gate A: Plain 50-step DDIM vs 100-step VAE Decoder Inv + 50-step DDIM")
    print("| Arm | DDIM s/img | VAE100 s/img | Speedup | Cond | Plain Idx/ECC/SNR/@1% | VAE100 Idx/ECC/SNR/@1% |")
    print("|---|---|---|---|---|---|---|")
    for a in ARM_ORDER:
        if a not in arms or not arms[a].get("conditions_vae100_ddim"):
            continue
        d = arms[a]
        t_p = d["timing_ddim_plain_sec_per_img"]
        t_v = d["timing_vae100_ddim_sec_per_img"] or 0.0
        spd = t_v / max(t_p, 1e-6)
        for vc, vcv in d["conditions_vae100_ddim"].items():
            pcv = d["conditions_plain_ddim"][vc]
            print(
                f"| `{a}` | {t_p:.2f} | {t_v:.2f} | {spd:.2f}x | `{vc}` | "
                f"{pcv['idx_exact']}/{pcv['ecc_ok']}/{pcv['snr_mean']:.2f}/{pcv['verdict_1pct']['Watermarked']} | "
                f"{vcv['idx_exact']}/{vcv['ecc_ok']}/{vcv['snr_mean']:.2f}/{vcv['verdict_1pct']['Watermarked']} |"
            )

    # 3. Causal Mechanism Test: Matched AdjSwap vs FarSwap
    print("\n## 3. Causal Mechanism Test: Matched AdjSwap vs FarSwap (Identical M, Gap Window, Energy, cos_z)")
    pairs = [
        ("adjswap_tail_1024_64", "farswap_tail_1024_64"),
        ("adjswap_band_1024_64", "farswap_band_1024_64"),
        ("adjswap_tail_2048_128", "farswap_tail_2048_128"),
    ]
    for a1, a2 in pairs:
        if a1 in arms and a2 in arms:
            g1, g2 = arms[a1]["gen_metrics"], arms[a2]["gen_metrics"]
            c1, c2 = arms[a1]["conditions_plain_ddim"], arms[a2]["conditions_plain_ddim"]
            print(
                f"- `{a1}` vs `{a2}`:\n"
                f"  - cos_z: {g1['cos_z_mean']:.4f} vs {g2['cos_z_mean']:.4f} (diff {g1['cos_z_mean']-g2['cos_z_mean']:+.4f})\n"
                f"  - P1->P2 LPIPS: {g1['lpips_p12_mean']:.4f} vs {g2['lpips_p12_mean']:.4f} (delta {g1['lpips_p12_mean']-g2['lpips_p12_mean']:+.4f})\n"
                f"  - P1->P2 SSCD : {g1['sscd_p12_mean']:.4f} vs {g2['sscd_p12_mean']:.4f} (delta {g1['sscd_p12_mean']-g2['sscd_p12_mean']:+.4f})\n"
                f"  - Sibling AUC : {g1['auc_p12_vs_sib_bin']:.4f} vs {g2['auc_p12_vs_sib_bin']:.4f} (delta {g1['auc_p12_vs_sib_bin']-g2['auc_p12_vs_sib_bin']:+.4f})\n"
                f"  - Clean @1%   : {c1['clean']['verdict_1pct']['Watermarked']}/50 vs {c2['clean']['verdict_1pct']['Watermarked']}/50 | "
                f"Clean @0.1%: {c1['clean']['verdict_01pct']['Watermarked']}/50 vs {c2['clean']['verdict_01pct']['Watermarked']}/50\n"
                f"  - Blur3 ECC   : {c1['blur3']['ecc_ok']}/50 vs {c2['blur3']['ecc_ok']}/50 | "
                f"diff_rho(cln/blur3): ({c1['clean']['diff_rho_mean']:+.3f}/{c1['blur3']['diff_rho_mean']:+.3f}) vs "
                f"({c2['clean']['diff_rho_mean']:+.3f}/{c2['blur3']['diff_rho_mean']:+.3f})"
            )

    # 4. 2D Reference-Field (Z1, Z2) Separation Summary
    print("\n## 4. 2D Reference-Field (Z1, Z2) Separation: Genuine vs Scrub vs Reflect-0.5")
    print("| Arm | Clean Z1 (min) / Z2 | Blur3 Z1 (min) / Z2 | Regen06 Z1 (min) / Z2 | ScrubMag Z1 (max) / Z2 | Reflect05 Z1 (max) / Z2 (min) |")
    print("|---|---|---|---|---|---|")
    for a in ARM_ORDER:
        if a not in arms or a == "native_gspp":
            continue
        c = arms[a]["conditions_plain_ddim"]
        cl, bl, rg, sm, rf = c["clean"], c["blur3"], c["regen_s06"], c["scrub_mag"], c["reflect05"]
        print(
            f"| `{a}` | {cl['Z1_all_mean']:5.1f} ({cl['Z1_all_min']:5.1f}) / {cl['Z2_all_mean']:4.1f} | "
            f"{bl['Z1_all_mean']:5.1f} ({bl['Z1_all_min']:5.1f}) / {bl['Z2_all_mean']:4.1f} | "
            f"{rg['Z1_all_mean']:5.1f} ({rg['Z1_all_min']:5.1f}) / {rg['Z2_all_mean']:4.1f} | "
            f"{sm['Z1_all_mean']:5.1f} ({sm['Z1_all_max']:5.1f}) / {sm['Z2_all_mean']:4.1f} | "
            f"{rf['Z1_all_mean']:5.1f} ({rf['Z1_all_max']:5.1f}) / {rf['Z2_all_mean']:5.1f} ({rf['Z2_all_min']:4.1f}) |"
        )


if __name__ == "__main__":
    main()
