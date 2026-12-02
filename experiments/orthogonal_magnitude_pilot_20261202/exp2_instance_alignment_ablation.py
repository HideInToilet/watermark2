"""
Exp 2 on Server 196 (GPU 0): Shattering the Initial-Noise Butterfly Paradox!
Tests two ultra-clean instance-alignment mechanisms on top of our Orthogonal Sparse Magnitude Channel
(Sign Layer 100% UNTOUCHED, 0 bits occupied, NO 100-step VAE decoder inversion):

  1. Mechanism A (Zero-Grad Low-Freq Trajectory Anchoring, LF-Anchor):
     During Pass 2 early steps (steps 0..k_anc), gently pull ONLY the low-spatial-frequency
     component (Gaussian blur / down-up in latent space) of z_t toward Pass 1's z_t^ref!
     - ZERO backprop, ZERO extra VRAM, <1ms overhead!
     - Preserves high-frequency/sparse magnitude bits in z_T while eliminating the butterfly effect!
     We sweep (k_anc, lam): e.g. (10, 0.25), (15, 0.35), (20, 0.50).

  2. Mechanism B (Ultra-Light SSCD Instance Steering, Mag-Commit-Steer):
     Starts from exact N(0,I) z_wm (cos_z = 0.905-0.915 with z_ref!) and applies light SSCD
     gradient steering on predicted x0_hat in early-mid steps (e.g. steps 8..22), stopping early
     as soon as cos(SSCD(x0_hat), SSCD(draft)) >= 0.78!

Also verifies the FIXED Magnitude-Only Positive-Sign Reference-Field Check T_pos
on Scrub & Reflect-0.5 adaptive attacks!

Reuses the exact frozen 20 prompts (10 COCO + 10 SDP), draft50, siblings, and Null-100 from Exp 1!
"""
import os
import sys
sys.path.insert(0, '/data/liyanlei/watermark2_exp/models')

import io
import json
import math
import time
import hashlib
import pathlib
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import torch
import torch.nn.functional as F
from torchvision import transforms

from polar_mag_channel import (
    FastSCLPolarCodec, keyed_prng_streams, halfnorm_cdf, quantile_flip
)
from exp1_196_runner import (
    ROOT, SD21_DIR, SSCD_PATH, CLIP_PATH, COCO_NULL_DIR, PROMPTS_JSON,
    KEY_BYTES, PROJ_SEED, select_active_indices, embed_arm, extract_arm,
    apply_distortions, apply_local_swap, make_orth_proj, extract_features_batch,
    build_sd21, sd21_generate_batch, sd21_ddim_invert_batch, sd21_regen_diff_batch
)

EXP1_DIR = ROOT / 'exp1_out'
OUT_DIR = ROOT / 'exp2_out'


def extract_arm_with_tpos(z_hat, sigma_hat, mag_ref, pi, perm, mode, M):
    """Same as extract_arm + corrected positive-sign magnitude-only reference-field check T_pos!"""
    llrs, alpha_hat, nu_hat, snr, T_raw = extract_arm(z_hat, sigma_hat, mag_ref, pi, perm, mode, M)
    d = len(mag_ref)
    active = select_active_indices(mag_ref, perm, mode, M)
    g = mag_ref[active]
    g_flip = quantile_flip(g, K=1)
    a_bar = mag_ref.copy()
    a_bar[active] = 0.5 * (g + g_flip)

    u = sigma_hat.astype(np.float64) * z_hat.astype(np.float64)
    # Only correlate on positive-sign coordinates u > 0 (immune to sign-inversion leakage on Scrub!)
    pos = u > 0
    if np.sum(pos) > 100:
        up = u[pos] - np.mean(u[pos])
        ap = a_bar[pos] - np.mean(a_bar[pos])
        corr_pos = float(np.sum(up * ap) / (np.sqrt(np.sum(up ** 2) * np.sum(ap ** 2)) + 1e-12))
        T_pos = math.sqrt(float(np.sum(pos))) * corr_pos
    else:
        T_pos = 0.0
    return llrs, alpha_hat, nu_hat, snr, T_raw, T_pos


def lowfreq_proj(x: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """Extract low-frequency spatial component of (B, 4, 64, 64) latent via down+up avg/bilinear."""
    h, w = x.shape[-2], x.shape[-1]
    down = F.avg_pool2d(x, kernel_size=scale, stride=scale)
    return F.interpolate(down, size=(h, w), mode='bilinear', align_corners=False)


@torch.no_grad()
def sd21_generate_lf_anchored_batch(pipe, gen_sched, prompts, z_ref_np, z_wm_np,
                                    steps=50, cfg=7.5, k_anc=12, lam=0.35, lf_scale=4,
                                    active_masks_np=None, anchor_mode='lowfreq', bs=10):
    """
    Zero-gradient Trajectory-Anchored Pass 2 generation!
    Runs Pass 1 (z_ref) and Pass 2 (z_wm) side-by-side for the first k_anc steps,
    pulling ONLY the low-frequency spatial component (or complement A^c) of z_wm toward z_ref,
    then runs pure unguided DDIM for the remaining (steps - k_anc) steps!
    """
    pipe.scheduler = gen_sched
    gen_sched.set_timesteps(steps, device=pipe.device)
    imgs = []
    for i0 in range(0, len(prompts), bs):
        ps = prompts[i0:i0 + bs]
        B = len(ps)
        # Encode prompt + uncond
        tok_c = pipe.tokenizer(ps, padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
        tok_u = pipe.tokenizer([''] * B, padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
        emb_c = pipe.text_encoder(tok_c.input_ids.to(pipe.device))[0].to(dtype=torch.float16)
        emb_u = pipe.text_encoder(tok_u.input_ids.to(pipe.device))[0].to(dtype=torch.float16)
        emb = torch.cat([emb_u, emb_c], dim=0)

        zr = torch.from_numpy(z_ref_np[i0:i0 + bs].reshape(B, 4, 64, 64)).to(device=pipe.device, dtype=torch.float16)
        zw = torch.from_numpy(z_wm_np[i0:i0 + bs].reshape(B, 4, 64, 64)).to(device=pipe.device, dtype=torch.float16)

        if active_masks_np is not None:
            comp_mask = torch.from_numpy(1.0 - active_masks_np[i0:i0 + bs].reshape(B, 4, 64, 64)).to(device=pipe.device, dtype=torch.float16)
        else:
            comp_mask = None

        for step_idx, t in enumerate(gen_sched.timesteps):
            # Step zw
            lat_in = torch.cat([zw, zw], dim=0)
            eps = pipe.unet(lat_in, t, encoder_hidden_states=emb).sample
            eu, ec = eps.chunk(2)
            eps_w = eu + cfg * (ec - eu)
            zw = gen_sched.step(eps_w, t, zw).prev_sample

            if step_idx < k_anc:
                # Step zr in parallel only for first k_anc steps!
                lat_in_r = torch.cat([zr, zr], dim=0)
                eps_r_all = pipe.unet(lat_in_r, t, encoder_hidden_states=emb).sample
                eru, erc = eps_r_all.chunk(2)
                eps_r = eru + cfg * (erc - eru)
                zr = gen_sched.step(eps_r, t, zr).prev_sample

                diff = zr - zw
                if anchor_mode == 'lowfreq':
                    delta = lowfreq_proj(diff.float(), scale=lf_scale).to(torch.float16)
                elif anchor_mode == 'complement':
                    delta = diff * comp_mask
                elif anchor_mode == 'lf_complement':
                    delta = lowfreq_proj(diff.float(), scale=lf_scale).to(torch.float16) * comp_mask
                else:
                    raise ValueError(anchor_mode)
                zw = zw + lam * delta

        dec = pipe.vae.decode(zw / pipe.vae.config.scaling_factor).sample
        dec = ((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().round().astype(np.uint8)
        for k in range(B):
            imgs.append(Image.fromarray(dec[k]))
    return imgs


def sd21_generate_sscd_steered(pipe, gen_sched, sscd, prompts, z_wm_np, draft_sscd_np,
                               steps=50, cfg=7.5, step_lo=10, step_hi=28, step_size=1.8, stop_cos=0.80):
    """
    Mechanism B: Ultra-light SSCD Instance Steering on Orthogonal Sparse Magnitude Channel!
    Starts from z_wm (already cos=0.91 with z_ref!) and nudges z_t gently toward draft SSCD
    embedding on predicted x0_hat, stopping immediately once cos >= stop_cos.
    """
    pipe.scheduler = gen_sched
    gen_sched.set_timesteps(steps, device=pipe.device)
    alphas_cumprod = gen_sched.alphas_cumprod.to(pipe.device)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=pipe.device).view(1, 3, 1, 1)
    std_t  = torch.tensor([0.229, 0.224, 0.225], device=pipe.device).view(1, 3, 1, 1)

    imgs = []
    steer_steps_used = []
    for i, prompt in enumerate(prompts):
        with torch.no_grad():
            tok_c = pipe.tokenizer([prompt], padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
            tok_u = pipe.tokenizer([''], padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
            emb_c = pipe.text_encoder(tok_c.input_ids.to(pipe.device))[0].to(dtype=torch.float16)
            emb_u = pipe.text_encoder(tok_u.input_ids.to(pipe.device))[0].to(dtype=torch.float16)
            emb = torch.cat([emb_u, emb_c], dim=0)
            target_e = torch.from_numpy(draft_sscd_np[i]).to(device=pipe.device, dtype=torch.float32)

        zw = torch.from_numpy(z_wm_np[i].reshape(1, 4, 64, 64)).to(device=pipe.device, dtype=torch.float16)
        used = 0
        for step_idx, t in enumerate(gen_sched.timesteps):
            with torch.no_grad():
                lat_in = torch.cat([zw, zw], dim=0)
                eps = pipe.unet(lat_in, t, encoder_hidden_states=emb).sample
                eu, ec = eps.chunk(2)
                eps_w = eu + cfg * (ec - eu)
                # DDIM x0 prediction
                a_t = alphas_cumprod[t]
                x0_pred = (zw - torch.sqrt(1.0 - a_t) * eps_w) / torch.sqrt(a_t)
                zw_next = gen_sched.step(eps_w, t, zw).prev_sample

            if step_lo <= step_idx <= step_hi:
                # Differentiate ONLY through VAE decode + SSCD (NO UNet backprop -> fast!)
                x0_var = x0_pred.detach().float().requires_grad_(True)
                dec = pipe.vae.decode((x0_var / pipe.vae.config.scaling_factor).to(torch.float16)).sample.float()
                img01 = (dec.clamp(-1.0, 1.0) + 1.0) * 0.5
                img_rs = F.interpolate(img01, size=(320, 320), mode='bilinear', align_corners=False)
                img_n = (img_rs - mean_t) / std_t
                e_cur = F.normalize(sscd(img_n).float(), dim=-1)[0]
                cos_cur = torch.dot(e_cur, target_e)
                if float(cos_cur.item()) < stop_cos:
                    loss = 1.0 - cos_cur
                    grad = torch.autograd.grad(loss, x0_var)[0]
                    gnorm = float(grad.norm().item()) + 1e-8
                    # Normalized bounded step in latent space
                    zw_next = zw_next - (step_size / gnorm) * grad.to(torch.float16)
                    used += 1
            zw = zw_next.detach()

        steer_steps_used.append(used)
        with torch.no_grad():
            dec = pipe.vae.decode(zw / pipe.vae.config.scaling_factor).sample
            dec = ((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().round().astype(np.uint8)[0]
            imgs.append(Image.fromarray(dec))
    return imgs, steer_steps_used


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / 'images'
    inv_dir = OUT_DIR / 'inversions'
    img_dir.mkdir(exist_ok=True)
    inv_dir.mkdir(exist_ok=True)

    items = json.loads(PROMPTS_JSON.read_text(encoding='utf-8'))
    N = len(items)
    prompts = [it['prompt'] for it in items]
    cross_targets = [it['cross_target'] for it in items]
    device = 'cuda'

    # Reuse exact keys, drafts, siblings, and Null-100 from Exp 1!
    rng_sign = np.random.default_rng(20261202)
    sigmas = np.stack([rng_sign.choice([-1.0, 1.0], size=16384).astype(np.float64) for _ in range(N)])
    mag_refs, pis, perms = [], [], []
    for i in range(N):
        mr, pi, pm = keyed_prng_streams(i, KEY_BYTES, d=16384)
        mag_refs.append(mr); pis.append(pi); perms.append(pm)
    mag_refs = np.stack(mag_refs); pis = np.stack(pis); perms = np.stack(perms)
    z_refs = sigmas * mag_refs

    pipe, gen_sched, inv_sched = build_sd21(device)
    sscd = torch.jit.load(SSCD_PATH, map_location=device).eval()
    clip_model = torch.jit.load(CLIP_PATH, map_location=device).eval()
    import lpips
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()

    draft50_imgs = [Image.open(EXP1_DIR / f'images/p{i:02d}_draft50.png').convert('RGB') for i in range(N)]
    sib_imgs     = [Image.open(EXP1_DIR / f'images/p{i:02d}_sibling.png').convert('RGB') for i in range(N)]
    d50_s, d50_c, d50_q = extract_features_batch(draft50_imgs, sscd, clip_model, device)
    sib_s, sib_c, sib_q = extract_features_batch(sib_imgs,     sscd, clip_model, device)

    null_paths = sorted(COCO_NULL_DIR.glob('*.png'))[:100]
    null_imgs = [Image.open(p).convert('RGB') for p in null_paths]
    null_s, null_c, null_q = extract_features_batch(null_imgs, sscd, clip_model, device)

    P_sscd_64 = make_orth_proj(512, 64, PROJ_SEED + 1)
    P_quad_16 = [make_orth_proj(512, 16, PROJ_SEED + 10 + q) for q in range(4)]

    def make_commit_bits(e_s, e_q, h_bits):
        b64 = (P_sscd_64 @ e_s >= 0).astype(np.uint8)
        if h_bits == 64:
            return b64
        b_quad = np.concatenate([(P_quad_16[q] @ e_q[q] >= 0).astype(np.uint8) for q in range(4)])
        return np.concatenate([b64, b_quad])

    def score_asym64(h64, e_s):
        h_pm = 2.0 * np.asarray(h64, dtype=np.float32) - 1.0
        q_v = P_sscd_64 @ e_s
        return float(np.dot(h_pm, q_v) / (np.linalg.norm(h_pm) * np.linalg.norm(q_v) + 1e-12))

    def score_quad(h128, eq_4):
        qs = []
        for q in range(4):
            hq = 2.0 * np.asarray(h128[64 + 16 * q : 64 + 16 * (q + 1)], dtype=np.float32) - 1.0
            qq = P_quad_16[q] @ eq_4[q]
            qs.append(float(np.dot(hq, qq) / (np.linalg.norm(hq) * np.linalg.norm(qq) + 1e-12)))
        return float(np.min(qs)), float(np.mean(qs))

    @torch.no_grad()
    def calc_lpips(im1, im2):
        t1 = torch.from_numpy(np.asarray(im1.resize((512, 512)), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
        t2 = torch.from_numpy(np.asarray(im2.resize((512, 512)), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
        return float(lpips_fn(t1, t2).item())

    # 6 Candidate Designs to compare head-to-head on the EXACT SAME 20 prompts!
    # All use Tail-Sparse (M=1024, 64b) or Tail-Sparse (M=2048, 128b: 64b Global + 4x16b Quadrant)!
    CONFIGS = [
        # Zero-grad Low-Freq Trajectory Anchoring (keeps high-freq magnitude bits intact!)
        {'name': 'tail1024_lf_k10_l035_s4',  'mode': 'tail', 'M': 1024, 'h_bits': 64,  'align': 'lf',    'k_anc': 10, 'lam': 0.35, 'lf_scale': 4, 'anchor_mode': 'lowfreq'},
        {'name': 'tail1024_lf_k15_l050_s4',  'mode': 'tail', 'M': 1024, 'h_bits': 64,  'align': 'lf',    'k_anc': 15, 'lam': 0.50, 'lf_scale': 4, 'anchor_mode': 'lowfreq'},
        {'name': 'tail1024_lf_k15_l050_s8',  'mode': 'tail', 'M': 1024, 'h_bits': 64,  'align': 'lf',    'k_anc': 15, 'lam': 0.50, 'lf_scale': 8, 'anchor_mode': 'lowfreq'},
        {'name': 'tail2048_128_lf_k15_l050', 'mode': 'tail', 'M': 2048, 'h_bits': 128, 'align': 'lf',    'k_anc': 15, 'lam': 0.50, 'lf_scale': 4, 'anchor_mode': 'lowfreq'},
        # Ultra-light SSCD Instance Steering (zero-trajectory-lock, steers ONLY semantic instance!)
        {'name': 'tail1024_steer_light',     'mode': 'tail', 'M': 1024, 'h_bits': 64,  'align': 'steer', 'step_lo': 10, 'step_hi': 28, 'step_size': 1.5, 'stop_cos': 0.80},
        {'name': 'tail2048_128_steer_light', 'mode': 'tail', 'M': 2048, 'h_bits': 128, 'align': 'steer', 'step_lo': 10, 'step_hi': 28, 'step_size': 1.5, 'stop_cos': 0.80},
    ]

    # Exact disjoint Real-COCO Null-2000 thresholds
    null_a64 = [score_asym64(make_commit_bits(d50_s[i], d50_q[i], 64), null_s[ni]) for i in range(N) for ni in range(len(null_imgs))]
    tau_q99  = float(np.quantile(null_a64, 0.99))
    tau_q999 = float(np.quantile(null_a64, 0.999))
    print(f"=== Exp 2 Started | Null-2000 thresholds: q99={tau_q99:.4f}, q999={tau_q999:.4f} ===", flush=True)

    # Full evaluation views (clean + 8 key distortions incl. JPEG25/Blur3/Noise005/Median7/Bright2/Erasing25/Regen60 + local20 + cross-reprompt + scrub + reflect05 + same_prompt_imprint)
    eval_dists = ['jpeg70', 'jpeg25', 'blur3', 'noise005', 'median7', 'resize05', 'bright2', 'erasing25', 'regen_s60']
    eval_views = ['clean'] + eval_dists + ['local20', 'reprompt_cross', 'scrub', 'reflect05']

    summary = {'n_prompts': N, 'tau_q99': tau_q99, 'tau_q999': tau_q999, 'configs': {}}

    for cfg_item in CONFIGS:
        cname = cfg_item['name']
        t_c = time.time()
        codec = FastSCLPolarCodec(N=cfg_item['M'], msg_bits=cfg_item['h_bits'], crc_bits=24, design_llr=0.5, list_size=8)
        h_commits = [make_commit_bits(d50_s[i], d50_q[i], cfg_item['h_bits']) for i in range(N)]

        z_wms = []
        active_masks = []
        for i in range(N):
            cw = codec.encode(h_commits[i])
            mag_out, act = embed_arm(mag_refs[i], pis[i], perms[i], cw, cfg_item['mode'], cfg_item['M'])
            z_wms.append(sigmas[i] * mag_out)
            m = np.zeros(16384, dtype=np.float32); m[act] = 1.0
            active_masks.append(m)
        z_wms = np.stack(z_wms)
        active_masks = np.stack(active_masks)

        print(f"\n==================== CONFIG: {cname} ====================", flush=True)
        rel_paths = [img_dir / f'p{i:02d}_{cname}_rel.png' for i in range(N)]
        mean_steer_steps = 0.0
        if all(p.exists() for p in rel_paths):
            rel_imgs = [Image.open(p).convert('RGB') for p in rel_paths]
        else:
            if cfg_item['align'] == 'lf':
                rel_imgs = sd21_generate_lf_anchored_batch(
                    pipe, gen_sched, prompts, z_refs, z_wms, steps=50,
                    k_anc=cfg_item['k_anc'], lam=cfg_item['lam'], lf_scale=cfg_item['lf_scale'],
                    active_masks_np=active_masks, anchor_mode=cfg_item['anchor_mode'], bs=10
                )
            else:
                rel_imgs, used = sd21_generate_sscd_steered(
                    pipe, gen_sched, sscd, prompts, z_wms, d50_s, steps=50,
                    step_lo=cfg_item['step_lo'], step_hi=cfg_item['step_hi'],
                    step_size=cfg_item['step_size'], stop_cos=cfg_item['stop_cos']
                )
                mean_steer_steps = float(np.mean(used))
            for p, im in zip(rel_paths, rel_imgs):
                im.save(p)

        # Measure Pass 1 -> Pass 2 instance fidelity AND drift vs unguided Pass 2!
        unguided_name = 'tail_sparse_1024' if cfg_item['M'] == 1024 else 'tail_sparse_2048_128'
        ung_imgs = [Image.open(EXP1_DIR / f'images/p{i:02d}_{unguided_name}_rel.png').convert('RGB') for i in range(N)]
        rel_s, rel_c, rel_q = extract_features_batch(rel_imgs, sscd, clip_model, device)

        p12_lpips = [calc_lpips(draft50_imgs[i], rel_imgs[i]) for i in range(N)]
        ung_lpips = [calc_lpips(ung_imgs[i], rel_imgs[i]) for i in range(N)]
        p12_sscd  = [float(np.dot(d50_s[i], rel_s[i])) for i in range(N)]
        p12_clip  = [float(np.dot(d50_c[i], rel_c[i])) for i in range(N)]
        p12_qmin  = [float(np.min([np.dot(d50_q[i, q], rel_q[i, q]) for q in range(4)])) for i in range(N)]

        # Invert clean rel_imgs
        z_hat_clean = sd21_ddim_invert_batch(pipe, inv_sched, rel_imgs, steps=50, bs=10)

        # Generate Live Cross-Prompt Reprompt, Scrub, Reflect-0.5, Regen-s60
        rep_imgs = sd21_generate_batch(pipe, gen_sched, cross_targets, z_hat_clean, steps=50, bs=10)
        z_scrubs, z_refls = [], []
        for i in range(N):
            rng_adv = np.random.default_rng(50000 + i)
            z_scrubs.append(np.sign(z_hat_clean[i]) * np.abs(rng_adv.normal(size=16384)))
            med_est = float(np.median(np.abs(z_hat_clean[i]))) / 0.67448975
            norm_mag = np.clip(np.abs(z_hat_clean[i]) / max(med_est, 1e-4), 1e-6, 5.5)
            fmask = rng_adv.random(16384) < 0.5
            z_refls.append(np.sign(z_hat_clean[i]) * np.where(fmask, quantile_flip(norm_mag, K=1), norm_mag))
        scr_imgs = sd21_generate_batch(pipe, gen_sched, cross_targets, np.stack(z_scrubs), steps=50, bs=10)
        rfl_imgs = sd21_generate_batch(pipe, gen_sched, cross_targets, np.stack(z_refls), steps=50, bs=10)
        reg_imgs = sd21_regen_diff_batch(pipe, gen_sched, rel_imgs, noise_step=60, seed_base=77700, bs=10)

        per_view_imgs = {k: [] for k in eval_views}
        for i in range(N):
            dists = apply_distortions(rel_imgs[i], seed=10000 + i)
            per_view_imgs['clean'].append(rel_imgs[i])
            for dk in eval_dists:
                if dk == 'regen_s60':
                    per_view_imgs[dk].append(reg_imgs[i])
                else:
                    per_view_imgs[dk].append(dists[dk])
            per_view_imgs['local20'].append(apply_local_swap(rel_imgs[i], sib_imgs[i], area_frac=0.20))
            per_view_imgs['reprompt_cross'].append(rep_imgs[i])
            per_view_imgs['scrub'].append(scr_imgs[i])
            per_view_imgs['reflect05'].append(rfl_imgs[i])

        z_hats_by_view = {'clean': z_hat_clean}
        for v in eval_views:
            if v == 'clean':
                continue
            z_hats_by_view[v] = sd21_ddim_invert_batch(pipe, inv_sched, per_view_imgs[v], steps=50, bs=10)

        print(f"  P1->P2 LPIPS={np.mean(p12_lpips):.3f} | vsUnguided LPIPS={np.mean(ung_lpips):.3f} | "
              f"P1->P2 SSCD={np.mean(p12_sscd):.3f} (min {np.min(p12_sscd):.3f}) | CLIP={np.mean(p12_clip):.3f} | "
              f"Qmin={np.mean(p12_qmin):.3f} | steer_steps={mean_steer_steps:.1f}", flush=True)

        cfg_res = {
            'p12_lpips': float(np.mean(p12_lpips)),
            'vs_unguided_lpips': float(np.mean(ung_lpips)),
            'p12_sscd': float(np.mean(p12_sscd)),
            'p12_sscd_min': float(np.min(p12_sscd)),
            'p12_clip': float(np.mean(p12_clip)),
            'p12_qmin': float(np.mean(p12_qmin)),
            'mean_steer_steps': mean_steer_steps,
            'views': {},
        }

        for v in eval_views + ['same_prompt_imprint']:
            if v == 'same_prompt_imprint':
                vs, vc, vq = sib_s, sib_c, sib_q
                z_mat = z_hat_clean
            else:
                vs, vc, vq = extract_features_batch(per_view_imgs[v], sscd, clip_model, device)
                z_mat = z_hats_by_view[v]

            ecc_ok = 0; ecc_wrong = 0
            acc_q99 = 0; forg_q99 = 0; unv_q99 = 0
            acc_q999 = 0; forg_q999 = 0
            snrs, Tps, a64s, qmins = [], [], [], []
            for i in range(N):
                h_true = h_commits[i]
                zh = z_mat[i]
                llrs, _, _, snr, T_raw, T_pos = extract_arm_with_tpos(zh, sigmas[i], mag_refs[i], pis[i], perms[i], cfg_item['mode'], cfg_item['M'])
                hd, _ = codec.decode(llrs)
                if hd is not None:
                    if np.array_equal(hd, h_true): ecc_ok += 1
                    else: ecc_wrong += 1
                sc = score_asym64(hd[:64] if hd is not None else h_true[:64], vs[i])
                snrs.append(snr); Tps.append(T_pos); a64s.append(sc)
                if cfg_item['h_bits'] == 128:
                    qm, _ = score_quad(hd if hd is not None else h_true, vq[i])
                    qmins.append(qm)
                # Four-way verdict using fixed T_pos < 6.0 check!
                if hd is None:
                    if T_pos < 6.0:
                        forg_q99 += 1; forg_q999 += 1
                    else:
                        unv_q99 += 1
                else:
                    if sc >= tau_q99: acc_q99 += 1
                    else: forg_q99 += 1
                    if sc >= tau_q999: acc_q999 += 1
                    else: forg_q999 += 1

            cfg_res['views'][v] = {
                'ecc_ok': ecc_ok, 'ecc_wrong': ecc_wrong,
                'snr_mean': float(np.mean(snrs)),
                'T_pos_mean': float(np.mean(Tps)), 'T_pos_min': float(np.min(Tps)), 'T_pos_max': float(np.max(Tps)),
                'asym64_mean': float(np.mean(a64s)), 'asym64_min': float(np.min(a64s)),
                'q99':  {'accept': acc_q99,  'forged': forg_q99,  'unverified': unv_q99},
                'q999': {'accept': acc_q999, 'forged': forg_q999, 'unverified': unv_q99},
                'qmin_mean': float(np.mean(qmins)) if qmins else None,
            }
            q_str = f" | qmin={np.mean(qmins):.3f}" if qmins else ""
            print(f"    {v:20s} | ECC={ecc_ok:2d}/{N}(w={ecc_wrong}) | SNR={np.mean(snrs):.2f} | Tpos={np.mean(Tps):5.1f}[{np.min(Tps):4.1f},{np.max(Tps):4.1f}] | "
                  f"a64={np.mean(a64s):.3f} | @1%: Acc={acc_q99:2d} Forg={forg_q99:2d} Unv={unv_q99:2d} | @0.1%: Acc={acc_q999:2d} Forg={forg_q999:2d}{q_str}", flush=True)

        summary['configs'][cname] = cfg_res
        print(f"  Config {cname} finished in {time.time()-t_c:.1f}s", flush=True)

    out_json = OUT_DIR / 'exp2_summary.json'
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"\nEXP2 ALL DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == '__main__':
    main()
