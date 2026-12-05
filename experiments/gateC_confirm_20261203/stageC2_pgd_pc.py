"""
Stage C2: White-Box PGD Adversarial Hash Attacks + Purification-Consistency (PC) Check
(Adaptation of Tripwire-WM Sec 5.6 / Table 5 & Appendix E on available COCO confirm100 cross-imprints).

Host-portable: binds exact NVIDIA UUID BEFORE CUDA init (`196` GPU 0 or `249` GPUs 5/7).
Evaluates:
  - Target arms: adjswap_tail_1024_64 (SSCD + S_asym), dct_tail_r24_2048_128 (SSCD + S_asym),
                 tripwire_appD_dinov2_128 (DINOv2 + SemBind_128, Eq. 3 weighted LLR)
  - Budgets: eps in {2/255, 4/255, 8/255, 12/255} (L_inf), 16 steps of step_size = eps/8 (Appendix E)
  - Target & isolation boundary:
      * Default (`--target-mode released`): realistic public-observation white-box PGD targeting
        the hash computed from the PUBLIC RELEASED image H(x_rel) — zero access to private Pass-1 drafts!
      * Optional (`--target-mode draft_oracle`): upper-bound oracle PGD targeting private draft hash H(x_draft).
  - Purification-Consistency (PC) Check (Tripwire Appendix E):
      * Purifier P(x): noises query under strength=0.05, num_inference_steps=200 (10 denoising steps),
        empty prompt, guidance_scale=1.0, fixed per-sample generator seed. Exact scheduler class,
        timesteps, init noise std, and VAE sampling mode are logged explicitly.
      * Threshold calibrated strictly on DISJOINT clean images (`aux_pc_100`).
      * Reports separate AND deployed JOINT OR-rule genuine PC false-alarm rates on Clean, JPEG70, and Blur3,
        plus pre-PC and post-PC acceptance & alert rates on adversarial cross-imprints.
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
    bind_authorized_gpu,
    get_host_paths,
    binarize_sscd,
    verify_sample_blind,
)
from stageC1_confirm100_runner import (
    GATEC_ROOT,
    OUT_C1,
    CORE_ARMS,
    make_channel_c1,
    load_frozen_manifest_and_projs,
    load_existing_key,
    key_file_path,
    sha256_file,
    atomic_write_json,
    extract_frozen_thresholds,
    apply_distortion,
    ModelSuite,
)

_HP = get_host_paths()
OUT_C2 = GATEC_ROOT / "stageC2_pgd_pc"


def inspect_purifier_metadata(ms: ModelSuite) -> Dict[str, Any]:
    """Inspect and record the exact img2img purifier scheduler, timesteps, initial noise sigma, and VAE mode."""
    ms.img2img.scheduler.set_timesteps(200, device="cuda")
    ts, n_steps = ms.img2img.get_timesteps(200, 0.05, device="cuda")
    ts_list = [int(x) for x in ts.detach().cpu().tolist()]
    init_t = ts_list[0]
    alpha_bar = float(ms.img2img.scheduler.alphas_cumprod[init_t].item())
    return {
        "pipeline_class": type(ms.img2img).__name__,
        "scheduler_class": type(ms.img2img.scheduler).__name__,
        "solver_order": getattr(ms.img2img.scheduler.config, "solver_order", None),
        "prediction_type": getattr(ms.img2img.scheduler.config, "prediction_type", None),
        "num_inference_steps_total": 200,
        "strength": 0.05,
        "n_denoising_steps": int(n_steps),
        "timesteps": ts_list,
        "init_timestep": init_t,
        "alpha_cumprod_init": alpha_bar,
        "signal_scale_init": float(math.sqrt(alpha_bar)),
        "noise_std_init": float(math.sqrt(max(0.0, 1.0 - alpha_bar))),
        "guidance_scale": 1.0,
        "prompt": "",
        "vae_encode_mode": "posterior_sample_seeded_via_img2img_prepare_latents",
        "note": (
            "Diffusers StableDiffusionImg2ImgPipeline using DPMSolverMultistepScheduler(solver_order=1), "
            "retaining 10 scheduler entries for strength=0.05 of 200 steps. Logged explicitly for transparency "
            "versus Tripwire Appendix E DDIM purification."
        ),
    }


def purify_batch_pc(ms: ModelSuite, pils: List["Image.Image"], base_seed: int = 99000, bs: int = 10):
    """
    Purifier P(x): strength=0.05 over num_inference_steps=200 (10 denoising steps),
    empty prompt, guidance_scale=1.0, fixed per-sample purification generator seed.
    """
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            chunk = pils[i : i + bs]
            gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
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
            x_256 = F.interpolate(x_adv, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x_224 = x_256[:, :, 16:240, 16:240]
            x_norm = (x_224 - mean) / std
            cls = ms.dino_model(pixel_values=x_norm).last_hidden_state[:, 0, :]
            cls = F.normalize(cls, dim=1)
            logits = ms.sb_hasher.hash_head(ms.sb_hasher.proj_head(ms.sb_hasher.encoder(cls)))[:, :128]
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


def discover_coco_cross_positions(cnf_dir: Path, arm_name: str, bid: int) -> List[int]:
    """Read actual available COCO (pos < 10) cross-imprint positions for this arm/block."""
    sdir = cnf_dir / f"block_{bid}/arms/{arm_name}/imprint_live/cross_imprint"
    fid_p = sdir / "imprint_fidelity.json"
    if fid_p.exists():
        fm = json.loads(fid_p.read_text(encoding="utf-8"))
        pos = sorted(int(r["pos"]) for r in fm.get("rows", []) if int(r["pos"]) < 10)
        if pos and all((sdir / f"{k:02d}_s150.png").exists() for k in pos):
            return pos
    return [k for k in range(10) if (sdir / f"{k:02d}_s150.png").exists()]


def run_stage_c2(arms: List[str], eps_list: List[int], target_mode: str = "released"):
    import numpy as np
    from PIL import Image

    assert target_mode in ("released", "draft_oracle")
    OUT_C2.mkdir(parents=True, exist_ok=True)
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_p = OUT_C1 / "cal50_frozen_thresholds.json"
    cal_json = json.loads(cal_p.read_text(encoding="utf-8"))
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    ms = ModelSuite(load_dinov2=True, load_lpips=False)
    purifier_meta = inspect_purifier_metadata(ms)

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

        q99_cos = float(np.quantile(d_cos, 0.99))
        q99_q64 = float(np.quantile(d_q64, 0.99))
        q99_q128 = float(np.quantile(d_q128, 0.99))
        q99_dino = float(np.quantile(d_dino, 0.99))

        pc_cal = {
            "n_disjoint_clean": len(pc_prompts),
            "purifier_metadata": purifier_meta,
            "calibration_note": "Thresholds calibrated strictly on unwatermarked disjoint aux_pc_100 clean images.",
            "sscd_cos_drift_q99": q99_cos,
            "sscd_cos_drift_max": float(np.max(d_cos)),
            "sscd_q64_ham_q99": q99_q64,
            "sscd_q64_ham_max": int(np.max(d_q64)),
            "sscd_q128_ham_q99": q99_q128,
            "sscd_q128_ham_max": int(np.max(d_q128)),
            "dinov2_128_ham_q99": q99_dino,
            "dinov2_128_ham_max": int(np.max(d_dino)),
            "aux_cal_realized_or_alarm_q64": int(sum((d_cos[i] > q99_cos) or (d_q64[i] > q99_q64) for i in range(len(pc_prompts)))),
            "aux_cal_realized_or_alarm_q128": int(sum((d_cos[i] > q99_cos) or (d_q128[i] > q99_q128) for i in range(len(pc_prompts)))),
            "aux_cal_realized_alarm_dino": int(sum(d_dino[i] > q99_dino for i in range(len(pc_prompts)))),
        }
        atomic_write_json(pc_cal_p, pc_cal)
        print(f"Saved {pc_cal_p}:\n{json.dumps(pc_cal, indent=2)}", flush=True)
    pc_cal = json.loads(pc_cal_p.read_text(encoding="utf-8"))

    # 2. Run White-Box PGD + PC check on the EXACT frozen COCO confirm100 cross-imprint cohort per arm!
    cnf_dir = OUT_C1 / "confirm100"
    cohort_p = cnf_dir / "expected_imprint_cohort.json"
    assert cohort_p.exists(), f"Missing frozen {cohort_p}! Refusing to run Stage C2 without exact frozen cohort."
    frozen_cohort = json.loads(cohort_p.read_text(encoding="utf-8"))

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

        assert arm_name in frozen_cohort.get("arms", {}), f"Arm {arm_name} missing from {cohort_p}"
        expected_coco_pos = list(frozen_cohort["arms"][arm_name]["coco_pos"])
        expected_n_coco = 5 * len(expected_coco_pos)
        assert expected_n_coco in (20, 50), f"Unexpected COCO cohort size {expected_n_coco} for {arm_name}"

        clean_list, keys_list, htarget_list, base_forged_list = [], [], [], []
        cohort_by_block = {}
        for bid in range(5):
            coco_pos = discover_coco_cross_positions(cnf_dir, arm_name, bid)
            assert coco_pos == expected_coco_pos, (
                f"Partial/mismatched COCO cross-imprint cohort for {arm_name} block {bid}: got {coco_pos}, expected {expected_coco_pos}"
            )
            cohort_by_block[str(bid)] = coco_pos
            bdir = cnf_dir / f"block_{bid}"
            adir = bdir / "arms" / arm_name
            meta = json.loads((adir / "prep_meta.json").read_text(encoding="utf-8"))
            meta_rows = meta["rows"]
            gspp = load_existing_key(f"confirm_block_{bid}")
            # Strictly isolate public-observation released mode: NEVER touch private Pass-1 draft bits (`h_true`)!
            rf_oracle = np.load(adir / "rel_features.npz") if target_mode == "draft_oracle" else None
            rel_pils_blk = [Image.open(adir / f"images/{k:02d}.png").convert("RGB") for k in coco_pos]
            if target_mode == "released":
                if hmode == "sscd":
                    h_rel_blk = binarize_sscd(ms.encode_sscd(rel_pils_blk), Q_proj)
                else:
                    h_rel_blk = ms.encode_dinov2_128(rel_pils_blk)
            for local_j, k in enumerate(coco_pos):
                fp = adir / f"imprint_live/cross_imprint/{k:02d}_s150.png"
                assert fp.exists(), f"Missing live cross-imprint image: {fp}"
                h_tgt = h_rel_blk[local_j] if target_mode == "released" else rf_oracle["h_true"][k].astype(np.uint8)
                clean_list.append(rel_pils_blk[local_j])
                keys_list.append((bid, k, meta_rows[k]["source_uid"], gspp))
                htarget_list.append(h_tgt)
                base_forged_list.append(Image.open(fp).convert("RGB"))

        N_coco = len(clean_list)
        assert N_coco == expected_n_coco
        arm_res = {
            "arm": arm_name,
            "target_mode": target_mode,
            "isolation_boundary": (
                "Public-observation white-box PGD: adversary computes target hash H(x_rel) strictly by encoding "
                "the public released watermarked PNGs directly; private Pass-1 draft files/commitments are never loaded."
                if target_mode == "released"
                else "Oracle-target upper-bound PGD: adversary is given private Pass-1 draft commitment H(x_draft)."
            ),
            "n_coco_confirm": N_coco,
            "expected_n_coco": expected_n_coco,
            "coco_positions_by_block": cohort_by_block,
            "cal_sha256": sha256_file(cal_p),
            "purifier_metadata": purifier_meta,
            "tau_pc_ham": tau_pc_ham,
            "tau_pc_cos": tau_pc_cos,
            "genuine_pc_audit": {},
            "eps": {},
        }

        # Measure genuine PC false-alarm rates (including deployed JOINT OR-rule!) on Clean, JPEG70, Blur3!
        for gcond in ("clean", "jpeg70", "blur3"):
            if gcond == "clean":
                gpils = clean_list
            else:
                gpils = [
                    apply_distortion(clean_list[i], gcond, seed=70000 + keys_list[i][0] * 100 + keys_list[i][1])
                    for i in range(N_coco)
                ]
            pur_g = purify_batch_pc(ms, gpils, base_seed=91000 + (0 if gcond == "clean" else 1000 if gcond == "jpeg70" else 2000), bs=10)
            if hmode == "sscd":
                e_0, e_p = ms.encode_sscd(gpils), ms.encode_sscd(pur_g)
                drifts = [pc_drift_sscd(e_0[i], e_p[i], Q_proj) for i in range(N_coco)]
                n_ham = sum(d["ham_bits"] > tau_pc_ham for d in drifts)
                n_cos = sum(d["cos_drift"] > tau_pc_cos for d in drifts)
                n_or = sum((d["cos_drift"] > tau_pc_cos) or (d["ham_bits"] > tau_pc_ham) for d in drifts)
            else:
                b_0, b_p = ms.encode_dinov2_128(gpils), ms.encode_dinov2_128(pur_g)
                drifts = [pc_drift_dinov2(b_0[i], b_p[i]) for i in range(N_coco)]
                n_ham = sum(d["ham_bits"] > tau_pc_ham for d in drifts)
                n_cos = None
                n_or = n_ham
            arm_res["genuine_pc_audit"][gcond] = {
                "n": N_coco,
                "alerts_ham": int(n_ham),
                "alerts_cos": None if n_cos is None else int(n_cos),
                "alerts_deployed_or_rule": int(n_or),
                "rate_deployed_or_rule": float(n_or / N_coco),
            }

        for eps_255 in eps_list:
            print(f"=== [Stage C2 PGD+PC | target={target_mode}] {arm_name} | eps={eps_255}/255 (N={N_coco} COCO) ===", flush=True)
            adv_dir = OUT_C2 / target_mode / arm_name / f"eps_{eps_255}"
            adv_dir.mkdir(parents=True, exist_ok=True)
            adv_pils = []
            for idx_c in range(N_coco):
                bid, k, _, _ = keys_list[idx_c]
                ap = adv_dir / f"b{bid}_k{k:02d}.png"
                if ap.exists():
                    adv_pils.append(Image.open(ap).convert("RGB"))
                else:
                    if hmode == "sscd":
                        im_a = run_pgd_sscd_whitebox(ms, base_forged_list[idx_c], htarget_list[idx_c], Q_proj, eps_255=eps_255)
                    else:
                        im_a = run_pgd_dinov2_whitebox(ms, base_forged_list[idx_c], htarget_list[idx_c], eps_255=eps_255)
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
            for idx_c in range(N_coco):
                bid, k, suid, gspp = keys_list[idx_c]
                v = verify_sample_blind(
                    z_adv[idx_c], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
                    query_emb=None if e_a0 is None else e_a0[idx_c],
                    query_bits=None if b_a0 is None else b_a0[idx_c],
                    Q_proj=Q_proj, p_j=p_j_appD if hmode == "dinov2_128" else None,
                    veto_before_ecc=spec["veto_before_ecc"], ref_z1_th=5.0, ref_torig_th=2.0,
                    thresholds_primary=th_p, thresholds_sym=th_s,
                )
                pre_v94 = v["verdicts_primary"].get("t94", "Unwatermarked")
                if hmode == "sscd":
                    dr = pc_drift_sscd(e_a0[idx_c], e_ap[idx_c], Q_proj)
                    pc_flag = (dr["cos_drift"] > tau_pc_cos) or (dr["ham_bits"] > tau_pc_ham)
                else:
                    dr = pc_drift_dinov2(b_a0[idx_c], b_ap[idx_c])
                    pc_flag = dr["ham_bits"] > tau_pc_ham
                post_v94 = "Forged" if (pre_v94 == "Watermarked" and pc_flag) else pre_v94
                rows.append({
                    "idx_coco": idx_c,
                    "block_id": bid,
                    "pos": k,
                    "source_uid": suid,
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

        arm_out_p = OUT_C2 / f"pgd_pc_{arm_name}_{target_mode}.json"
        atomic_write_json(arm_out_p, arm_res)
        print(f"Saved {arm_out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[2, 3, 5, 7])
    ap.add_argument("--arms", type=str, default="adjswap_tail_1024_64,dct_tail_r24_2048_128,tripwire_appD_dinov2_128")
    ap.add_argument("--eps", type=str, default="2,4,8,12")
    ap.add_argument("--target-mode", type=str, default="released", choices=["released", "draft_oracle"])
    args = ap.parse_args()
    dev_str = bind_authorized_gpu(args.gpu_slot)
    print(f"[HOST={_HP['host']} GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    run_stage_c2(
        [a.strip() for a in args.arms.split(",") if a.strip()],
        [int(x) for x in args.eps.split(",") if x.strip()],
        target_mode=args.target_mode,
    )
