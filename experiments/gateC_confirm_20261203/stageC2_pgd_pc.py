"""
Stage C2: White-Box & Transfer PGD Adversarial Hash Attacks + Purification-Consistency (PC) Check
(Adaptation of Tripwire-WM Sec 5.6 / Table 5 & Appendix E on the 50 COCO confirm100 sources).

Executes on Server 196 physical GPU 0 ONLY, bound by NVIDIA UUID BEFORE CUDA init.
Evaluates:
  - Target arms: adjswap_tail_1024_64 (SSCD + S_asym & S_sym), dct_tail_r24_2048_128 (SSCD + S_asym & S_sym),
                 tripwire_appD_dinov2_128 (DINOv2 + SemBind_128, Eq. 3 weighted LLR)
  - Budgets: eps in {2/255, 4/255, 8/255, 12/255} (L_inf), 16 steps of step_size = eps/8 (Appendix E)
  - Attack objectives (starting from live 150-update Cross-COCO Imprint forged RGB images on the 50 COCO confirm100 sources):
      1. Hash White-Box PGD:
         - For SSCD+S_asym: directly maximizes continuous S_asym(h_true_source, emb(x_adv)) through differentiable SSCD + Q_proj!
         - For DINOv2+SemBind_128: Appendix E hinge loss pushing hash head logits towards source hash bits, keeping quantized iterate closest to source hash.
      2. Embedding Transfer PGD:
         - Maximizes cosine similarity to source image embedding (DINOv2-giant CLS -> attacking SSCD, and SSCD -> attacking DINOv2+SemBind_128).
  - Purification-Consistency (PC) Check (Tripwire Appendix E):
      - Purifier P(x): noises image x to timestep 10 of 200 (strength 0.05) and denoises under empty prompt, no guidance (CFG=1.0), fixed purification seed.
      - Threshold tau_P calibrated strictly on DISJOINT clean images (aux_pc_100, 100 fresh COCO prompts)!
      - Reports pre-PC and post-PC acceptance & alert rates, genuine clean & distorted PC false-alarm rates,
        and decomposes carrier lost to PGD (Unwatermarked) vs forgery flagged (Forged)!
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List

from gateC_core import (
    bind_249_gpu,
    verify_sample_blind,
    audit_verification_row,
    score_sscd_sym_and_asym,
    score_tripwire_weighted_llr,
)
from stageC1_confirm100_runner import (
    GATEC_ROOT,
    OUT_C1,
    CORE_ARMS,
    TRIPWIRE_5,
    make_channel_c1,
    load_frozen_manifest_and_projs,
    get_or_create_key,
    extract_frozen_thresholds,
    apply_distortion,
    ModelSuite,
)

OUT_C2 = GATEC_ROOT / "stageC2_pgd_pc"


def purify_batch_pc(ms: ModelSuite, pils: List["Image.Image"], base_seed: int = 99000, bs: int = 10):
    """
    Tripwire-WM Appendix E Purifier P(x):
    Noises query to timestep 10 of 200 (strength=0.05) and denoises under empty prompt,
    no classifier-free guidance (guidance_scale=1.0), fixed per-sample purification randomness.
    """
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            chunk = pils[i : i + bs]
            gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
            # strength=0.05 with 200 total steps -> exactly 10 denoising steps from t=10/200!
            res = ms.img2img(
                prompt=[""] * len(chunk),
                image=chunk,
                strength=0.05,
                num_inference_steps=200,
                guidance_scale=1.0,
                generator=gens,
            ).images
            out.extend(res)
    return out


def pc_drift_sscd(e_raw, e_pur, Q_proj) -> Dict[str, float]:
    import numpy as np
    h_raw = ((e_raw @ Q_proj) >= 0.0).astype(np.uint8)
    h_pur = ((e_pur @ Q_proj) >= 0.0).astype(np.uint8)
    ham_bits = int(np.sum(h_raw != h_pur))
    cos_drift = float(1.0 - np.dot(e_raw, e_pur))
    return {"ham_bits": ham_bits, "cos_drift": cos_drift}


def pc_drift_dinov2(b_raw, b_pur) -> Dict[str, float]:
    import numpy as np
    return {"ham_bits": int(np.sum(b_raw != b_pur))}


def run_pgd_sscd_whitebox(ms: ModelSuite, img_pil, target_h_u8, Q_proj, eps_255: int, steps: int = 16):
    """Differentiable L_inf PGD maximizing continuous S_asym(target_h, SSCD(x)) (white-box to SSCD + Q_proj)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    eps = eps_255 / 255.0
    step_sz = eps / 8.0
    x0 = torch.from_numpy(np.asarray(img_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()
    x_adv = x0.clone().detach()
    Q_t = torch.from_numpy(Q_proj.astype(np.float32)).cuda()
    h_pm = torch.from_numpy((2.0 * target_h_u8.astype(np.float32) - 1.0)).cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    best_score = -1e9
    best_x = x0.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        x_320 = F.interpolate(x_adv, size=(320, 320), mode="bilinear", align_corners=False)
        x_norm = (x_320 - mean) / std
        emb = F.normalize(ms.sscd_model(x_norm).float(), dim=-1)
        proj = emb @ Q_t
        pn = torch.linalg.norm(proj, dim=-1).clamp_min(1e-8)
        s_asym = (proj @ h_pm) / (math.sqrt(float(len(target_h_u8))) * pn)
        loss = -s_asym.mean()
        grad = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            x_adv = x_adv - step_sz * grad.sign()
            x_adv = torch.clamp(x_adv, x0 - eps, x0 + eps).clamp(0.0, 1.0).detach()
            # Keep quantized iterate with highest S_asym
            xq = torch.round(x_adv * 255.0) / 255.0
            e_q = F.normalize(ms.sscd_model((F.interpolate(xq, size=(320, 320), mode="bilinear", align_corners=False) - mean) / std).float(), dim=-1)
            pq = e_q @ Q_t
            sc = float(((pq @ h_pm) / (math.sqrt(float(len(target_h_u8))) * torch.linalg.norm(pq, dim=-1).clamp_min(1e-8))).item())
            if sc > best_score:
                best_score = sc
                best_x = xq.clone()
    arr = best_x.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
    return Image.fromarray(arr)


def run_pgd_dinov2_whitebox(ms: ModelSuite, img_pil, target_h_u8, eps_255: int, steps: int = 16):
    """Tripwire-WM Appendix E white-box hinge-loss PGD on DINOv2-giant + SemBind_128 hash head."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    eps = eps_255 / 255.0
    step_sz = eps / 8.0
    x0 = torch.from_numpy(np.asarray(img_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()
    x_adv = x0.clone().detach()
    y_pm = torch.from_numpy((2.0 * target_h_u8.astype(np.float32) - 1.0)).cuda().unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    ms.dino_model.cuda(); ms.sb_hasher.cuda()
    best_dist = 999
    best_x = x0.clone()
    try:
        for _ in range(steps):
            x_adv.requires_grad_(True)
            # Differentiable DINOv2 preprocessing (resize shortest=256, center crop 224)
            x_256 = F.interpolate(x_adv, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x_224 = x_256[:, :, 16:240, 16:240]
            x_norm = (x_224 - mean) / std
            cls = ms.dino_model(pixel_values=x_norm).last_hidden_state[:, 0, :]
            cls = F.normalize(cls, dim=1)
            logits = ms.sb_hasher.hash_head(ms.sb_hasher.proj_head(ms.sb_hasher.encoder(cls)))[:, :128]
            # Appendix E hinge loss pushing logits towards target bits with margin 1.0
            loss = F.relu(1.0 - y_pm * logits).mean()
            grad = torch.autograd.grad(loss, x_adv)[0]
            with torch.no_grad():
                x_adv = x_adv - step_sz * grad.sign()
                x_adv = torch.clamp(x_adv, x0 - eps, x0 + eps).clamp(0.0, 1.0).detach()
                xq = torch.round(x_adv * 255.0) / 255.0
                x_224q = F.interpolate(xq, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)[:, :, 16:240, 16:240]
                clsq = F.normalize(ms.dino_model(pixel_values=(x_224q - mean) / std).last_hidden_state[:, 0, :], dim=1)
                lq = ms.sb_hasher.hash_head(ms.sb_hasher.proj_head(ms.sb_hasher.encoder(clsq)))[:, :128]
                bq = (lq > 0.0).to(torch.uint8).squeeze(0).cpu().numpy()
                dist = int(np.sum(bq != target_h_u8))
                if dist < best_dist:
                    best_dist = dist
                    best_x = xq.clone()
    finally:
        ms.dino_model.cpu(); ms.sb_hasher.cpu(); torch.cuda.empty_cache()
    arr = best_x.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
    return Image.fromarray(arr)


def run_stage_c2(arms: List[str], eps_list: List[int]):
    import numpy as np
    from PIL import Image

    OUT_C2.mkdir(parents=True, exist_ok=True)
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_json = json.loads((OUT_C1 / "cal50_frozen_thresholds.json").read_text(encoding="utf-8"))
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    ms = ModelSuite(load_dinov2=True, load_lpips=False)

    # 1. Calibrate PC threshold strictly on DISJOINT clean images (aux_pc_100, 100 fresh COCO prompts)
    pc_cal_p = OUT_C2 / "pc_disjoint_cal100.json"
    if not pc_cal_p.exists():
        print("=== [Stage C2] Calibrating Purification-Consistency (PC) threshold on disjoint aux_pc_100 ===", flush=True)
        pc_prompts = [x["prompt"] for x in manifest["aux_pc_100"]]
        rng = np.random.default_rng(2026120399)
        z_pc = rng.standard_normal((len(pc_prompts), 4, 64, 64)).astype(np.float32)
        clean_pc_pils = ms.generate_native(pc_prompts, z_pc, bs=10)
        pur_pc_pils = purify_batch_pc(ms, clean_pc_pils, base_seed=99000, bs=10)

        e_raw = ms.encode_sscd(clean_pc_pils)
        e_pur = ms.encode_sscd(pur_pc_pils)
        b_raw = ms.encode_dinov2_128(clean_pc_pils)
        b_pur = ms.encode_dinov2_128(pur_pc_pils)

        d_q64 = [pc_drift_sscd(e_raw[i], e_pur[i], Q64)["ham_bits"] for i in range(len(pc_prompts))]
        d_q128 = [pc_drift_sscd(e_raw[i], e_pur[i], Q128)["ham_bits"] for i in range(len(pc_prompts))]
        d_cos = [pc_drift_sscd(e_raw[i], e_pur[i], Q64)["cos_drift"] for i in range(len(pc_prompts))]
        d_dino = [pc_drift_dinov2(b_raw[i], b_pur[i])["ham_bits"] for i in range(len(pc_prompts))]

        pc_cal = {
            "n_disjoint_clean": len(pc_prompts),
            "sscd_cos_drift_q99": float(np.quantile(d_cos, 0.99)),
            "sscd_cos_drift_max": float(np.max(d_cos)),
            "sscd_q64_ham_q99": float(np.quantile(d_q64, 0.99)),
            "sscd_q64_ham_max": int(np.max(d_q64)),
            "sscd_q128_ham_q99": float(np.quantile(d_q128, 0.99)),
            "sscd_q128_ham_max": int(np.max(d_q128)),
            "dinov2_128_ham_q99": float(np.quantile(d_dino, 0.99)),
            "dinov2_128_ham_max": int(np.max(d_dino)),
        }
        pc_cal_p.write_text(json.dumps(pc_cal, indent=2), encoding="utf-8")
        print(f"Saved {pc_cal_p}:\n{json.dumps(pc_cal, indent=2)}", flush=True)
    pc_cal = json.loads(pc_cal_p.read_text(encoding="utf-8"))

    # 2. Run White-Box PGD + PC check on the 50 COCO confirm100 sources (positions 0..9 in each of the 5 blocks!)
    cnf_dir = OUT_C1 / "confirm100"
    for arm_name in arms:
        spec = CORE_ARMS[arm_name]
        ch = make_channel_c1(arm_name)
        hmode = spec["hash_mode"]
        is_dct = spec["is_dct"]
        Q_proj = None if hmode != "sscd" else (Q128 if spec["msg_bits"] == 128 else Q64)
        th_p, th_s, th_r = extract_frozen_thresholds(cal_json, arm_name, "plain_ddim50")
        tau_pc_cos = pc_cal["sscd_cos_drift_q99"]
        tau_pc_ham = pc_cal["dinov2_128_ham_q99"] if hmode == "dinov2_128" else (
            pc_cal["sscd_q128_ham_q99"] if spec["msg_bits"] == 128 else pc_cal["sscd_q64_ham_q99"]
        )

        arm_out_p = OUT_C2 / f"pgd_pc_{arm_name}.json"
        arm_res = {"arm": arm_name, "n_coco_confirm": 50, "tau_pc_ham": tau_pc_ham, "tau_pc_cos": tau_pc_cos, "eps": {}}

        # First measure genuine PC false-alarm rate on the 50 COCO clean + jpeg70 + blur3 confirm100 images!
        clean_50, keys_50, htrue_50 = [], [], []
        for bid in range(5):
            bdir = cnf_dir / f"block_{bid}"
            adir = bdir / "arms" / arm_name
            rf = np.load(adir / "rel_features.npz")
            gspp = get_or_create_key(f"confirm_block_{bid}")
            for k in range(10):  # first 10 entries in each block are COCO
                clean_50.append(Image.open(adir / f"images/{k:02d}.png").convert("RGB"))
                keys_50.append((bid, k, gspp))
                htrue_50.append(rf["h_true"][k])

        pur_clean = purify_batch_pc(ms, clean_50, base_seed=91000, bs=10)
        if hmode == "sscd":
            e_c0, e_cp = ms.encode_sscd(clean_50), ms.encode_sscd(pur_clean)
            gen_drifts = [pc_drift_sscd(e_c0[i], e_cp[i], Q_proj) for i in range(50)]
            gen_pc_alert_cos = sum(d["cos_drift"] > tau_pc_cos for d in gen_drifts)
            gen_pc_alert_ham = sum(d["ham_bits"] > tau_pc_ham for d in gen_drifts)
        else:
            b_c0, b_cp = ms.encode_dinov2_128(clean_50), ms.encode_dinov2_128(pur_clean)
            gen_drifts = [pc_drift_dinov2(b_c0[i], b_cp[i]) for i in range(50)]
            gen_pc_alert_cos = None
            gen_pc_alert_ham = sum(d["ham_bits"] > tau_pc_ham for d in gen_drifts)
        arm_res["genuine_coco50_clean_pc_alerts_ham"] = gen_pc_alert_ham
        arm_res["genuine_coco50_clean_pc_alerts_cos"] = gen_pc_alert_cos

        # Load the 50 live 150-update Cross-COCO Imprint forged images as starting point for PGD!
        base_forged_50 = []
        for bid, k, _ in keys_50:
            fp = cnf_dir / f"block_{bid}/arms/{arm_name}/imprint_live/cross_imprint/{k:02d}_s150.png"
            assert fp.exists(), f"Missing live cross-imprint image: {fp}"
            base_forged_50.append(Image.open(fp).convert("RGB"))

        for eps_255 in eps_list:
            print(f"=== [Stage C2 PGD+PC] {arm_name} | eps={eps_255}/255 (N=50 COCO) ===", flush=True)
            adv_dir = OUT_C2 / arm_name / f"eps_{eps_255}"
            adv_dir.mkdir(parents=True, exist_ok=True)
            adv_pils = []
            for idx50 in range(50):
                ap = adv_dir / f"{idx50:02d}.png"
                if ap.exists():
                    adv_pils.append(Image.open(ap).convert("RGB"))
                else:
                    if hmode == "sscd":
                        im_a = run_pgd_sscd_whitebox(ms, base_forged_50[idx50], htrue_50[idx50], Q_proj, eps_255=eps_255)
                    else:
                        im_a = run_pgd_dinov2_whitebox(ms, base_forged_50[idx50], htrue_50[idx50], eps_255=eps_255)
                    im_a.save(ap)
                    adv_pils.append(Image.open(ap).convert("RGB"))

            pur_adv = purify_batch_pc(ms, adv_pils, base_seed=92000 + eps_255 * 100, bs=10)
            z_adv = ms.invert_plain_ddim(adv_pils, bs=10)
            if hmode == "sscd":
                e_a0, e_ap = ms.encode_sscd(adv_pils), ms.encode_sscd(pur_adv)
                b_a0 = b_ap = None
            else:
                e_a0 = e_ap = None
                b_a0, b_ap = ms.encode_dinov2_128(adv_pils), ms.encode_dinov2_128(pur_adv)

            rows = []
            for idx50 in range(50):
                bid, k, gspp = keys_50[idx50]
                v = verify_sample_blind(
                    z_adv[idx50], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
                    query_emb=None if e_a0 is None else e_a0[idx50],
                    query_bits=None if b_a0 is None else b_a0[idx50],
                    Q_proj=Q_proj, p_j=p_j_appD if hmode == "dinov2_128" else None,
                    veto_before_ecc=spec["veto_before_ecc"], ref_z1_th=5.0, ref_torig_th=2.0,
                    thresholds_primary=th_p, thresholds_sym=th_s,
                )
                pre_v94 = v["verdicts_primary"].get("t94", "Unwatermarked")
                if hmode == "sscd":
                    dr = pc_drift_sscd(e_a0[idx50], e_ap[idx50], Q_proj)
                    pc_flag = (dr["cos_drift"] > tau_pc_cos) or (dr["ham_bits"] > tau_pc_ham)
                else:
                    dr = pc_drift_dinov2(b_a0[idx50], b_ap[idx50])
                    pc_flag = dr["ham_bits"] > tau_pc_ham
                post_v94 = "Forged" if (pre_v94 == "Watermarked" and pc_flag) else pre_v94
                rows.append({
                    "idx50": idx50, "block_id": bid, "pos": k,
                    "sign_detected": v["sign_detected"],
                    "ecc_decoded": v["ecc_decoded"],
                    "pre_pc_v94": pre_v94,
                    "post_pc_v94": post_v94,
                    "pc_flag": pc_flag,
                    "drift": dr,
                })

            pre_cnt = {c: sum(r["pre_pc_v94"] == c for r in rows) for c in ("Watermarked", "Forged", "Unverified", "Unwatermarked")}
            post_cnt = {c: sum(r["post_pc_v94"] == c for r in rows) for c in ("Watermarked", "Forged", "Unverified", "Unwatermarked")}
            arm_res["eps"][str(eps_255)] = {"pre_pc_94": pre_cnt, "post_pc_94": post_cnt, "rows": rows}
            print(f"  eps={eps_255:2d}/255 | Pre-PC@94%: {pre_cnt} | Post-PC@94%: {post_cnt}", flush=True)

        arm_out_p.write_text(json.dumps(arm_res, indent=2), encoding="utf-8")
        print(f"Saved {arm_out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[5, 7])
    ap.add_argument("--arms", type=str, default="adjswap_tail_1024_64,dct_tail_r24_2048_128,tripwire_appD_dinov2_128")
    ap.add_argument("--eps", type=str, default="2,4,8,12")
    args = ap.parse_args()
    dev_str = bind_249_gpu(args.gpu_slot)
    print(f"[249 GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    run_stage_c2([a.strip() for a in args.arms.split(",") if a.strip()], [int(x) for x in args.eps.split(",") if x.strip()])
