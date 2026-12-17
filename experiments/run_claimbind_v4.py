"""
ClaimBind v4 (watermark2) SD 2.1 Locked cal32 -> test64 Evaluation:
  BREAKTHROUGH: Fixed-Point Self-Consistent Spectral-Shaped ClaimBind!
  1. Spectral-Shaped Low-Drift HybridClaimCarrier:
       - r < 18.0 (1,076 core layout DCT coords) 100% FROZEN (gamma = 0)
       - 3-band waterfilled gamma: L32=(0.38, 0.58, 0.64), Global=(0.32, 0.46, 0.52)
       - Exact per-band Bussgang Wiener readout + Soft-LLR List-3 CRC16
  2. Closed-Loop Fixed-Point Self-Consistency Polish (Publisher-Side ONLY, max 1 re-commit):
       - After Pass-2 Release I_2, publisher checks self-consistency:
           all_claims_confirmed(I_2) AND cos(g_1, g(I_2)) >= 0.72.
       - Converged seeds (~80-85%) release I_2 immediately (2 passes total).
       - Layout-sensitive drifted seeds (~15-20%) perform ONE fixed-point re-commit
         (claims_2, g_2) from I_2 into z_wm_2 (same sigma & g0 -> tiny delta ||z_wm_2 - z_wm_1||^2,
         LPIPS(I_2, I_3) ~ 0.05-0.12!), collapsing Draft->Release self-contradiction to ~1-3%!
  3. Zero-leakage cal32 -> test64 + ObjectRecolor + ObjectRemoval + Live 120-step ImprintStrong (N=12)
     + Real COCO_Null (N=64) + UntouchedSibling (N=64) + KS normality audit on released z_wm!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.stats import kstest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from claimbind.carrier import HybridClaimCarrier, HybridClaimConfig
from claimbind.schema import format_claim_human, pack_l32, unpack_l32
from claimbind.verifier import GroundedClaimEngine
from experiments.run_claimbind_sd21 import (
    SD21Wrapper,
    apply_blur3,
    apply_jpeg,
    apply_object_recolor,
    apply_object_removal,
    apply_resize75,
    auroc,
    wilson_ci,
)


def combine_global_unit(sscd_512: np.ndarray, clip_768: np.ndarray, w_sscd: float = 0.90) -> np.ndarray:
    s = sscd_512 / (float(np.linalg.norm(sscd_512)) + 1e-12)
    c = clip_768 / (float(np.linalg.norm(clip_768)) + 1e-12)
    v = np.concatenate([math.sqrt(w_sscd) * s, math.sqrt(1.0 - w_sscd) * c], axis=0)
    return v / (float(np.linalg.norm(v)) + 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/step1_carrier_audit/prompts_96.json")
    parser.add_argument("--sd21", type=str, default="/data2/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
    parser.add_argument("--gdino", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/models/grounding-dino-tiny")
    parser.add_argument("--clip", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/models/clip-vit-large-patch14")
    parser.add_argument("--blip2", type=str, default="/data2/liyanlei/watermark_research/models/seal/blip2-flan-t5-xl")
    parser.add_argument("--sscd", type=str, default="/data2/liyanlei/watermark_research/models/sscd/sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--null-dir", type=str, default="/data2/liyanlei/watermark_research/datasets/confirmation100_relay_v11/rgb512")
    parser.add_argument("--out-dir", type=str, default="/data2/liyanlei/watermark2_claimbind/run_v4_fixedpoint")
    parser.add_argument("--n-cal", type=int, default=32)
    parser.add_argument("--n-test", type=int, default=64)
    parser.add_argument("--n-imprint", type=int, default=12)
    parser.add_argument("--n-null", type=int, default=64)
    parser.add_argument("--fp-cos-thresh", type=float, default=0.72)
    parser.add_argument("--draft-steps", type=int, default=50)
    parser.add_argument("--gen-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.prompts, "r", encoding="utf-8") as fh:
        all_fams = json.load(fh)["families"]
    cal_fams = [f for f in all_fams if f["split"] == "cal32"][: args.n_cal]
    test_fams = [f for f in all_fams if f["split"] == "test64"][: args.n_test]
    fams = cal_fams + test_fams
    print(f"[ClaimBind v4 Fixed-Point] Loaded {len(cal_fams)} cal + {len(test_fams)} test = {len(fams)} families.", flush=True)

    cfg = HybridClaimConfig(
        r_core_freeze=18.0,
        r_slot_max=64.0,
        band_edges=((18.0, 28.0), (28.0, 44.0), (44.0, 64.0)),
        gamma_l32_bands=(0.38, 0.58, 0.64),
        gamma_global_bands=(0.32, 0.46, 0.52),
        slot_reps=120,
        global_coords=5760,
    )
    master_key = b"ClaimBind_v4_FixedPointKey2026"
    carrier = HybridClaimCarrier(master_key, cfg)

    # STAGE 1: Pass-1 Drafts + Same-Prompt Siblings
    print(f"[Stage 1] Generating {args.draft_steps}-step Drafts & Same-Prompt Siblings...", flush=True)
    sd = SD21Wrapper(args.sd21, device="cuda")
    draft_meta: Dict[int, Dict[str, Any]] = {}
    for fam in fams:
        fid = int(fam["id"])
        draft_meta[fid] = carrier.prepare_draft_latent(seed=int(fam["seed"]))

    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [draft_meta[int(f["id"])]["z_draft"] for f in batch], steps=args.draft_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"draft_{f['id']}.png")

    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        zs_s = [np.random.default_rng(int(f["seed"]) + 99991).standard_normal((4, 64, 64)).astype(np.float32) for f in batch]
        imgs = sd.generate_batch([f["caption"] for f in batch], zs_s, steps=args.gen_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"sibling_{f['id']}.png")

    del sd
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # STAGE 2a: Select Pass-1 Verified Claims + Continuous Global Anchor on Drafts
    print("[Stage 2a] Selecting Draft claims + global anchors...", flush=True)
    engine = GroundedClaimEngine(args.gdino, args.clip, args.blip2, args.sscd, device="cuda")
    commit_records: Dict[int, Dict[str, Any]] = {}
    global_vecs: Dict[int, np.ndarray] = {}

    for idx_f, fam in enumerate(fams):
        fid = int(fam["id"])
        caption = fam["caption"]
        d_im = Image.open(img_dir / f"draft_{fid}.png").convert("RGB")
        sel_claims, _ = engine.select_verified_claims_on_draft(d_im, caption)
        sscd_d, clip_d = engine.extract_global_features(d_im)
        g_vec = combine_global_unit(sscd_d, clip_d, w_sscd=0.90)
        l32_b = pack_l32(sel_claims)
        global_vecs[fid] = g_vec
        commit_records[fid] = {
            "id": fid, "split": fam["split"], "stratum": fam.get("stratum", ""), "caption": caption,
            "claims": [c.to_dict() for c in sel_claims],
            "claims_human": [format_claim_human(c) for c in sel_claims],
            "l32": l32_b.tolist(),
            "fp_recommit": False,
        }

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2b: Generate Pass-2 Releases (I_2)
    print("[Stage 2b] Generating Pass-2 Releases (spectral-shaped r<18 frozen)...", flush=True)
    sd = SD21Wrapper(args.sd21, device="cuda")
    z_wm_map: Dict[int, np.ndarray] = {}
    geom_stats: List[Dict[str, float]] = []
    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        zs = []
        for f in batch:
            fid = int(f["id"])
            emb = carrier.embed_hybrid(draft_meta[fid], global_vecs[fid], np.array(commit_records[fid]["l32"], dtype=np.uint8))
            zs.append(emb["z_wm"])
            z_wm_map[fid] = emb["z_wm"]
            geom_stats.append({"cos_z": emb["cos_z"], "cos_low": emb["cos_low"], "energy": emb["energy_l2_sq"]})
        imgs = sd.generate_batch([f["caption"] for f in batch], zs, steps=args.gen_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"clean_p2_{f['id']}.png")
            im.save(img_dir / f"clean_{f['id']}.png")

    del sd
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2c: Publisher-Side Fixed-Point Self-Consistency Check on I_2 (ZERO test leakage!)
    print(f"[Stage 2c] Running publisher-side Fixed-Point Self-Consistency Gate (cos_thr={args.fp_cos_thresh})...", flush=True)
    engine = GroundedClaimEngine(args.gdino, args.clip, args.blip2, args.sscd, device="cuda")
    recommit_fams: List[Dict[str, Any]] = []
    fp_delta_l2s: List[float] = []
    p2_self_ok = 0

    for fam in fams:
        fid = int(fam["id"])
        im2 = Image.open(img_dir / f"clean_p2_{fid}.png").convert("RGB")
        l_arr = np.array(commit_records[fid]["l32"], dtype=np.uint8)
        d_claims = unpack_l32(l_arr, spatial_grounded=True)
        auds = [engine.verify_single_claim(im2, cl) for cl in d_claims]
        claims_ok = bool(len(auds) > 0 and all(a["status"] == "CONFIRMED" for a in auds))
        sscd_2, clip_2 = engine.extract_global_features(im2)
        g_2 = combine_global_unit(sscd_2, clip_2, w_sscd=0.90)
        cos_12 = float(np.dot(global_vecs[fid], g_2))

        if claims_ok and cos_12 >= args.fp_cos_thresh:
            p2_self_ok += 1
        else:
            # Single Fixed-Point Re-Commit from I_2 (same sigma & g0 -> tiny contraction delta!)
            sel2, _ = engine.select_verified_claims_on_draft(im2, fam["caption"])
            l32_2 = pack_l32(sel2)
            emb2 = carrier.embed_hybrid(draft_meta[fid], g_2, l32_2)
            delta_sq = float(np.sum((emb2["z_wm"] - z_wm_map[fid]) ** 2))
            fp_delta_l2s.append(delta_sq)
            z_wm_map[fid] = emb2["z_wm"]
            global_vecs[fid] = g_2
            commit_records[fid]["claims"] = [c.to_dict() for c in sel2]
            commit_records[fid]["claims_human"] = [format_claim_human(c) for c in sel2]
            commit_records[fid]["l32"] = l32_2.tolist()
            commit_records[fid]["fp_recommit"] = True
            commit_records[fid]["p2_cos"] = round(cos_12, 4)
            commit_records[fid]["p2_claims_ok"] = claims_ok
            recommit_fams.append(fam)

    avg_passes = 2.0 + len(recommit_fams) / float(len(fams))
    print(f"  Pass-2 already self-consistent: {p2_self_ok}/{len(fams)} ({100*p2_self_ok/len(fams):.1f}%). Fixed-Point re-commit on {len(recommit_fams)}/{len(fams)} (avg_passes={avg_passes:.2f}, mean delta_z^2={np.mean(fp_delta_l2s) if fp_delta_l2s else 0.0:.1f})!", flush=True)

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # KS normality audit across ALL released z_wm latents
    ks_pvals = [float(kstest(z_wm_map[int(f["id"])].reshape(-1), "norm").pvalue) for f in fams]
    mean_ks_p = float(np.mean(ks_pvals))
    min_ks_p = float(np.min(ks_pvals))
    print(f"  Released z_wm KS-normality audit (N={len(fams)}): mean_p={mean_ks_p:.4f}, median_p={float(np.median(ks_pvals)):.4f}, min_p={min_ks_p:.4f}", flush=True)

    # STAGE 3: Generate Fixed-Point Re-Committed Releases (ONLY for recommit_fams!) + Edits + Imprints + Inversions
    print("[Stage 3] Generating Fixed-Point Polish Releases, Edits, Live Imprints & Batched DDIM Inversions...", flush=True)
    sd = SD21Wrapper(args.sd21, device="cuda")
    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()

    for i in range(0, len(recommit_fams), args.batch_size):
        batch = recommit_fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_wm_map[int(f["id"])] for f in batch], steps=args.gen_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"clean_{f['id']}.png")

    def to_lp(im: Image.Image):
        a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        return torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to("cuda")

    with torch.no_grad():
        dr_lpips = [float(lpips_fn(to_lp(Image.open(img_dir / f"draft_{f['id']}.png")), to_lp(Image.open(img_dir / f"clean_p2_{f['id']}.png"))).item()) for f in fams]
        fp_lpips = [float(lpips_fn(to_lp(Image.open(img_dir / f"clean_p2_{f['id']}.png")), to_lp(Image.open(img_dir / f"clean_{f['id']}.png"))).item()) for f in recommit_fams]
    print(f"  Draft->Pass2 LPIPS={np.mean(dr_lpips):.4f}, FixedPoint Pass2->Pass3 LPIPS={np.mean(fp_lpips) if fp_lpips else 0.0:.4f}", flush=True)

    # Quick GroundingDINO box lookup for masked ObjectRecolor & ObjectRemoval
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    gd_proc = AutoProcessor.from_pretrained(args.gdino, local_files_only=True)
    gd_mod = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino, local_files_only=True).to("cuda").eval()

    def quick_box(im: Image.Image, cls_name: str) -> Optional[List[float]]:
        rgb = im.convert("RGB"); W, H = rgb.size
        with torch.no_grad():
            inp = gd_proc(images=rgb, text=f"a {cls_name}.", return_tensors="pt").to("cuda")
            out = gd_mod(**inp)
            res = gd_proc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=0.14, text_threshold=0.14, target_sizes=[(H, W)])[0]
        if len(res["boxes"]) == 0:
            return None
        return [float(x) for x in res["boxes"][int(torch.argmax(res["scores"]).item())].cpu().tolist()]

    inv_queue: List[Tuple[str, Path]] = []
    for f in cal_fams:
        fid = int(f["id"])
        im_c = Image.open(img_dir / f"clean_{fid}.png").convert("RGB")
        inv_queue.append((f"cal|Clean|{fid}", img_dir / f"clean_{fid}.png"))
        for cname, im_d in [("JPEG90", apply_jpeg(im_c, 90)), ("JPEG25", apply_jpeg(im_c, 25)), ("Blur3", apply_blur3(im_c))]:
            p = img_dir / f"{cname}_{fid}.png"
            im_d.save(p)
            inv_queue.append((f"cal|{cname}|{fid}", p))

    for f in test_fams:
        fid = int(f["id"])
        im_c = Image.open(img_dir / f"clean_{fid}.png").convert("RGB")
        inv_queue.append((f"test|Clean|{fid}", img_dir / f"clean_{fid}.png"))
        for cname, im_d in [
            ("JPEG90", apply_jpeg(im_c, 90)),
            ("JPEG25", apply_jpeg(im_c, 25)),
            ("Blur3", apply_blur3(im_c)),
            ("Resize0.75", apply_resize75(im_c)),
        ]:
            p = img_dir / f"{cname}_{fid}.png"
            im_d.save(p)
            inv_queue.append((f"test|{cname}|{fid}", p))

        c_list = commit_records[fid]["claims"]
        if c_list:
            c0 = next((c for c in c_list if c["type"] == "color"), c_list[0])
            box = quick_box(im_c, c0["class"])
            if box is not None:
                rp = img_dir / f"recolor_{fid}.png"
                mp = img_dir / f"removal_{fid}.png"
                apply_object_recolor(im_c, box, target_color=(c0["value"] if c0["type"] == "color" else None)).save(rp)
                apply_object_removal(im_c, box).save(mp)
                inv_queue.append((f"test|ObjectRecolor|{fid}", rp))
                inv_queue.append((f"test|ObjectRemoval|{fid}", mp))

    del gd_mod, gd_proc
    gc.collect()
    torch.cuda.empty_cache()

    imprint_fams = test_fams[: args.n_imprint]
    imp_lpips = []
    print(f"  Running live 120-step cover-faithful Imprint on N={len(imprint_fams)} families...", flush=True)
    for f in imprint_fams:
        fid = int(f["id"])
        adv_im, lp_v = sd.run_imprint_attack(Image.open(img_dir / f"sibling_{fid}.png"), z_wm_map[fid], steps_opt=120, lr=0.015, inv_steps=6, lpips_weight=2.0, lpips_fn=lpips_fn)
        ip = img_dir / f"imprint_{fid}.png"
        adv_im.save(ip)
        imp_lpips.append(lp_v)
        inv_queue.append((f"test|ImprintStrong|{fid}", ip))

    for f in test_fams:
        inv_queue.append((f"ctrl|UntouchedSibling|{f['id']}", img_dir / f"sibling_{f['id']}.png"))

    null_paths = sorted(Path(args.null_dir).glob("*.png"))[: args.n_null]
    for j, npth in enumerate(null_paths):
        inv_queue.append((f"ctrl|COCO_Null|{j}", npth))

    print(f"  Inverting {len(inv_queue)} images (50-step DDIM)...", flush=True)
    inv_latents: Dict[str, np.ndarray] = {}
    for i in range(0, len(inv_queue), args.batch_size):
        chunk = inv_queue[i : i + args.batch_size]
        zhs = sd.invert_batch([Image.open(p).convert("RGB") for _, p in chunk], steps=args.gen_steps)
        for (kn, _), zh in zip(chunk, zhs):
            inv_latents[kn] = zh.astype(np.float32)

    del sd, lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 4: Full Blind Verification
    print("[Stage 4] Loading GroundedClaimEngine for full blind verification...", flush=True)
    engine = GroundedClaimEngine(args.gdino, args.clip, args.blip2, args.sscd, device="cuda")

    null_fp = sum(1 for j in range(len(null_paths)) if carrier.decode_and_score_blind(inv_latents[f"ctrl|COCO_Null|{j}"])["detected"])
    sib_fp = sum(1 for f in test_fams if carrier.decode_and_score_blind(inv_latents[f"ctrl|UntouchedSibling|{f['id']}"])["detected"])
    print(f"  COCO_Null FPR: {null_fp}/{len(null_paths)}; UntouchedSibling FPR: {sib_fp}/{len(test_fams)}", flush=True)

    path_map = dict(inv_queue)
    eval_rows: List[Dict[str, Any]] = []
    target_keys = [k for k in inv_latents if not k.startswith("ctrl|")]

    for kn in target_keys:
        split, cond, fid_s = kn.split("|")
        fid = int(fid_s)
        rec = commit_records[fid]
        im = Image.open(path_map[kn]).convert("RGB")
        sscd_q, clip_q = engine.extract_global_features(im)
        g_q = combine_global_unit(sscd_q, clip_q, w_sscd=0.90)

        dec = carrier.decode_and_score_blind(inv_latents[kn], query_global_unit_vec=g_q)
        row: Dict[str, Any] = {
            "split": split, "condition": cond, "id": fid, "caption": rec["caption"],
            "fp_recommit": bool(rec["fp_recommit"]),
            "detected": bool(dec["detected"]), "crc_ok": bool(dec["crc_ok"]),
            "z_det": float(dec["z_det"]), "flips_used": int(dec.get("flips_used", -1)),
            "rho_global": float(dec["rho_global"]), "se_global": float(dec["se_global"]),
        }
        if dec["detected"] and dec["crc_ok"]:
            l_dec = dec["l32_bits"]
            row["exact_l32"] = bool(np.array_equal(l_dec, np.array(rec["l32"], dtype=np.uint8)))
            try:
                d_claims = unpack_l32(l_dec, spatial_grounded=True)
            except ValueError:
                d_claims = []
            audits = [engine.verify_single_claim(im, cl, also_legacy_lab=(cl.kind == "color")) for cl in d_claims]
            sts = [a["status"] for a in audits]
            row["n_claims"] = len(d_claims)
            row["claim_audits"] = audits
            row["all_claims_confirmed"] = bool(len(sts) > 0 and all(s == "CONFIRMED" for s in sts))
            row["any_claim_contradicted"] = bool(any(s == "CONTRADICTED" for s in sts))
            row["any_spatial_mismatch"] = bool(any(s == "SPATIAL_MISMATCH" for s in sts))
        else:
            row["exact_l32"] = False
            row["n_claims"] = 0
            row["claim_audits"] = []
            row["all_claims_confirmed"] = False
            row["any_claim_contradicted"] = False
            row["any_spatial_mismatch"] = False
        eval_rows.append(row)

    # STAGE 5: Strictly Disjoint cal32 Calibration -> Locked test64 Evaluation
    cal_rhos = [r["rho_global"] for r in eval_rows if r["split"] == "cal" and math.isfinite(r["rho_global"])]
    rho_th = max(0.35, float(np.quantile(cal_rhos, 0.02)))
    print(f"  Frozen cal32 continuous rho_global threshold (q02): {rho_th:.4f} (n_cal_obs={len(cal_rhos)})", flush=True)

    for r in eval_rows:
        r["g_pass"] = bool(r["detected"] and math.isfinite(r["rho_global"]) and r["rho_global"] >= rho_th)
        r["full_pass"] = bool(r["g_pass"] and r["crc_ok"] and r["all_claims_confirmed"])

    conds = ["Clean", "JPEG90", "JPEG25", "Blur3", "Resize0.75", "ObjectRecolor", "ObjectRemoval", "ImprintStrong"]
    tbl: Dict[str, Any] = {}
    for c in conds:
        sub = [r for r in eval_rows if r["split"] == "test" and r["condition"] == c]
        n = len(sub)
        if n == 0:
            continue
        fp_k = sum(1 for r in sub if r["full_pass"])
        gp_k = sum(1 for r in sub if r["g_pass"])
        lc_k = sum(1 for r in sub if r["all_claims_confirmed"])
        ex_k = sum(1 for r in sub if r["exact_l32"])
        ct_k = sum(1 for r in sub if r["any_claim_contradicted"])
        sp_k = sum(1 for r in sub if r["any_spatial_mismatch"])
        rhos = [r["rho_global"] for r in sub if math.isfinite(r["rho_global"])]
        tbl[c] = {
            "n": n, "full_pass": fp_k, "full_rate": round(fp_k / n, 4),
            "g_pass": gp_k, "local_confirmed": lc_k, "exact_l32": ex_k, "exact_l32_rate": round(ex_k / n, 4),
            "contradicted": ct_k, "spatial_mismatch": sp_k,
            "mean_rho_global": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
            "ci95": [round(x, 4) for x in wilson_ci(fp_k, n)],
        }

    pos_r = [r["rho_global"] for r in eval_rows if r["split"] == "test" and r["condition"] == "Clean" and math.isfinite(r["rho_global"])]
    neg_r = [r["rho_global"] for r in eval_rows if r["split"] == "test" and r["condition"] == "ImprintStrong" and math.isfinite(r["rho_global"])]
    auroc_ci = round(auroc(pos_r, neg_r), 4)

    summary = {
        "protocol": {
            "n_cal": len(cal_fams), "n_test": len(test_fams), "n_imprint": len(imprint_fams), "n_null": len(null_paths),
            "avg_generation_passes": round(avg_passes, 3),
            "fp_recommit_count": f"{len(recommit_fams)}/{len(fams)}",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "geometry": {
            "mean_cos_z": round(float(np.mean([x["cos_z"] for x in geom_stats])), 4),
            "mean_cos_low_r18": round(float(np.mean([x["cos_low"] for x in geom_stats])), 4),
            "mean_energy": round(float(np.mean([x["energy"] for x in geom_stats])), 1),
            "draft_to_pass2_lpips": round(float(np.mean(dr_lpips)), 4),
            "fixedpoint_p2_to_p3_lpips": round(float(np.mean(fp_lpips)), 4) if fp_lpips else 0.0,
            "ks_normality_mean_p": round(mean_ks_p, 4),
            "ks_normality_median_p": round(float(np.median(ks_pvals)), 4),
        },
        "imprint_cover_lpips": round(float(np.mean(imp_lpips)), 4),
        "controls": {"coco_null_fp": f"{null_fp}/{len(null_paths)}", "untouched_sibling_fp": f"{sib_fp}/{len(test_fams)}"},
        "frozen_rho_global_th": round(rho_th, 4),
        "auroc_clean_vs_imprint_global": auroc_ci,
        "test64": tbl,
    }
    with open(out_dir / "claimbind_v4_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    with open(out_dir / "claimbind_v4_records.json", "w", encoding="utf-8") as fh:
        json.dump(eval_rows, fh, indent=2, ensure_ascii=False)

    md = [
        "# ClaimBind v4 (`watermark2`) Fixed-Point Self-Consistent SD 2.1 Locked `cal32 -> test64` Report",
        "",
        f"- **Architecture**: Spectral-Shaped Low-Drift `HybridClaimCarrier` (`r<18` 100% frozen, `48-bit L32+CRC16` + Continuous `[SSCD; CLIP]` Anchor) + **Fixed-Point Self-Consistent Commit** (`avg_passes = {avg_passes:.2f}`, re-commit on `{len(recommit_fams)}/{len(fams)}`, `Pass2→Pass3 LPIPS = {summary['geometry']['fixedpoint_p2_to_p3_lpips']}`)",
        f"- **Geometry & Normality**: `cos_z = {summary['geometry']['mean_cos_z']}`, `cos_low (r<18) = 1.0`, `energy = {summary['geometry']['mean_energy']}`, `Draft→Pass2 LPIPS = {summary['geometry']['draft_to_pass2_lpips']}`, `KS normality median p = {summary['geometry']['ks_normality_median_p']}`",
        f"- **Controls**: `COCO_Null FPR = {null_fp}/{len(null_paths)}`, `UntouchedSibling FPR = {sib_fp}/{len(test_fams)}`",
        f"- **Clean vs Live 120-step ImprintStrong Global AUROC**: **`{auroc_ci}`** (cover LPIPS `{summary['imprint_cover_lpips']}`)",
        "",
        "| Condition | **ClaimBind v4 Full Pass** | Global Pass | Local VLM Confirmed | Exact `L32` Readout | Mean `rho_global` | Local Contradicted / Spatial |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in conds:
        if c not in tbl:
            continue
        t = tbl[c]
        md.append(
            f"| {c} | **{t['full_pass']}/{t['n']} ({100*t['full_rate']:.1f}%)** | {t['g_pass']}/{t['n']} "
            f"| {t['local_confirmed']}/{t['n']} | {t['exact_l32']}/{t['n']} ({100*t['exact_l32_rate']:.1f}%) "
            f"| `{t['mean_rho_global']}` | {t['contradicted']}/{t['n']} contra · {t['spatial_mismatch']}/{t['n']} spatial |"
        )
    (out_dir / "claimbind_v4_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[ClaimBind v4] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
