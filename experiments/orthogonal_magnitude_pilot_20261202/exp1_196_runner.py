"""
Server 196 (RTX 3090 24GB, GPU 0 only) Batched Pilot Experiment 1:
Measure-Preserving Sparse & Tail-Selective Orthogonal Magnitude Channels for
Training-Free, Provably Undetectable, Instance-Level Forgery-Evident Watermarking.

Compares 5 EXACTLY provably undetectable (N(0, I_d), ZERO steering) magnitude channels
on 20 frozen prompts (10 COCO + 10 SDP) + 100 real COCO photos (Natural Null):
  1. tripwire_full_128    : M=16384 (100%),  h=128b (exact Tripwire-WM magnitude channel)
  2. random_sparse_4096   : M= 4096 (25.0%), h= 64b
  3. random_sparse_2048   : M= 2048 (12.5%), h= 64b
  4. tail_sparse_1024     : M= 1024 (6.25%), h= 64b
  5. tail_sparse_2048_128 : M= 2048 (12.5%), h=128b (64b Global SSCD + 4x16b Quadrant Local SSCD)
"""
import os
import sys
sys.path.insert(0, '/data/liyanlei/watermark2_exp/models')

import gc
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

ROOT = pathlib.Path('/data/liyanlei/watermark2_exp')
OUT_DIR = ROOT / 'exp1_out'
SD21_DIR = '/data/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base'
SSCD_PATH = str(ROOT / 'models/sscd_disc_mixup.torchscript.pt')
CLIP_PATH = str(ROOT / 'models/ViT-B-32.pt')
COCO_NULL_DIR = pathlib.Path('/data/liyanlei/genstego_sota_assets/datasets/coco2017/secret_500_512')
PROMPTS_JSON = ROOT / 'frozen_prompts_20.json'

ARMS = [
    {'name': 'tripwire_full_128',    'mode': 'full',   'M': 16384, 'h_bits': 128},
    {'name': 'random_sparse_4096',   'mode': 'sparse', 'M':  4096, 'h_bits':  64},
    {'name': 'random_sparse_2048',   'mode': 'sparse', 'M':  2048, 'h_bits':  64},
    {'name': 'tail_sparse_1024',     'mode': 'tail',   'M':  1024, 'h_bits':  64},
    {'name': 'tail_sparse_2048_128', 'mode': 'tail',   'M':  2048, 'h_bits': 128},
]

KEY_BYTES = hashlib.sha256(b'wm2_sparse_mag_pilot_v1_20261202').digest()
PROJ_SEED = 20261202


def select_active_indices(mag_ref, perm, mode, M):
    d = len(mag_ref)
    if mode == 'full':
        return np.arange(d, dtype=np.int64)
    elif mode == 'sparse':
        return perm[:M].astype(np.int64)
    elif mode == 'tail':
        rho = min(0.999, (M / d) * 1.18)
        u = halfnorm_cdf(mag_ref)
        in_tail = (u <= 0.5 * rho) | (u >= 1.0 - 0.5 * rho)
        tail_in_perm = perm[in_tail[perm]]
        assert len(tail_in_perm) >= M
        return tail_in_perm[:M].astype(np.int64)
    raise ValueError(mode)


def embed_arm(mag_ref, pi, perm, codeword, mode, M):
    active = select_active_indices(mag_ref, perm, mode, M)
    b = codeword.astype(np.uint8) ^ pi[active]
    g = mag_ref[active]
    g_flip = quantile_flip(g, K=1)
    mag_out = mag_ref.copy()
    mag_out[active] = np.where(b == 0, g, g_flip)
    return mag_out, active


def extract_arm(z_hat, sigma_hat, mag_ref, pi, perm, mode, M):
    d = len(mag_ref)
    active = select_active_indices(mag_ref, perm, mode, M)
    g = mag_ref[active]
    g_flip = quantile_flip(g, K=1)
    a_bar = mag_ref.copy()
    spread_sq = np.zeros(d, dtype=np.float64)
    a_bar[active] = 0.5 * (g + g_flip)
    spread_sq[active] = (0.5 * (g - g_flip)) ** 2

    u = sigma_hat.astype(np.float64) * z_hat.astype(np.float64)
    alpha_hat = float(np.clip(np.sum(u * a_bar) / (np.sum(a_bar ** 2) + 1e-12), 0.3, 3.0))
    nu2_hat = max(float(np.mean((u - alpha_hat * a_bar) ** 2) - np.mean((alpha_hat ** 2) * spread_sq)), 1e-4)
    uc = u - u.mean()
    abc = a_bar - a_bar.mean()
    corr = float(np.sum(uc * abc) / (np.sqrt(np.sum(uc ** 2) * np.sum(abc ** 2)) + 1e-12))
    T_stat = math.sqrt(d) * corr
    snr = alpha_hat / math.sqrt(nu2_hat)

    u_act = u[active]
    raw_llr = ((u_act - alpha_hat * g_flip) ** 2 - (u_act - alpha_hat * g) ** 2) / (2.0 * nu2_hat)
    llrs = np.where(pi[active] == 0, 1.0, -1.0) * raw_llr
    return llrs, alpha_hat, math.sqrt(nu2_hat), snr, T_stat


def apply_distortions(img: Image.Image, seed: int):
    rng = np.random.default_rng(seed)
    out = {}
    for q in (70, 25):
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=q)
        buf.seek(0)
        out[f'jpeg{q}'] = Image.open(buf).convert('RGB')
    out['blur3'] = img.filter(ImageFilter.GaussianBlur(radius=3))
    out['blur6'] = img.filter(ImageFilter.GaussianBlur(radius=6))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    for sig, tag in [(0.01, 'noise001'), (0.05, 'noise005')]:
        noisy = np.clip(arr + rng.normal(0.0, sig, size=arr.shape), 0.0, 1.0)
        out[tag] = Image.fromarray((noisy * 255.0).round().astype(np.uint8))
    out['median7'] = img.filter(ImageFilter.MedianFilter(size=7))
    w, h = img.size
    out['resize05'] = img.resize((w // 2, h // 2), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    out['bright2'] = ImageEnhance.Brightness(img).enhance(2.0)
    arr_e = np.asarray(img).copy()
    bh, bw = h // 2, w // 2
    y0 = int(rng.integers(0, h - bh))
    x0 = int(rng.integers(0, w - bw))
    arr_e[y0:y0 + bh, x0:x0 + bw] = 0
    out['erasing25'] = Image.fromarray(arr_e)
    return out


def apply_local_swap(base_img: Image.Image, donor_img: Image.Image, area_frac: float = 0.20):
    w, h = base_img.size
    side = int(round(math.sqrt(area_frac) * w))
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    a = np.asarray(base_img).copy()
    b = np.asarray(donor_img)
    a[y0:y0 + side, x0:x0 + side] = b[y0:y0 + side, x0:x0 + side]
    return Image.fromarray(a)


def make_orth_proj(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(in_dim, out_dim))
    Q, _ = np.linalg.qr(G)
    return Q[:, :out_dim].T.astype(np.float32)


@torch.no_grad()
def extract_features_batch(pil_list, sscd, clip_model, device, bs=32):
    tf_sscd = transforms.Compose([
        transforms.Resize((320, 320), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tf_clip = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    es_all, ec_all, eq_all = [], [], []
    for i0 in range(0, len(pil_list), bs):
        sub = pil_list[i0:i0 + bs]
        xs = torch.stack([tf_sscd(im) for im in sub]).to(device)
        xc = torch.stack([tf_clip(im) for im in sub]).to(device, dtype=torch.float16)
        es_all.append(F.normalize(sscd(xs).float(), dim=-1).cpu().numpy())
        ec_all.append(F.normalize(clip_model.encode_image(xc).float(), dim=-1).cpu().numpy())
        q_imgs = []
        for im in sub:
            w, h = im.size
            hw, hh = w // 2, h // 2
            q_imgs.extend([
                im.crop((0, 0, hw, hh)),
                im.crop((hw, 0, w, hh)),
                im.crop((0, hh, hw, h)),
                im.crop((hw, hh, w, h)),
            ])
        xq = torch.stack([tf_sscd(c) for c in q_imgs]).to(device)
        eq = F.normalize(sscd(xq).float(), dim=-1).cpu().numpy().reshape(len(sub), 4, 512)
        eq_all.append(eq)
    return np.concatenate(es_all, 0), np.concatenate(ec_all, 0), np.concatenate(eq_all, 0)


def build_sd21(device):
    from diffusers import StableDiffusionPipeline, DDIMScheduler, DDIMInverseScheduler
    pipe = StableDiffusionPipeline.from_pretrained(
        SD21_DIR,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    gen_sched = DDIMScheduler.from_config(pipe.scheduler.config)
    inv_sched = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler = gen_sched
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe, gen_sched, inv_sched


@torch.no_grad()
def sd21_generate_batch(pipe, gen_sched, prompts, z_batch_np, steps=50, cfg=7.5, bs=10):
    pipe.scheduler = gen_sched
    imgs = []
    for i0 in range(0, len(prompts), bs):
        ps = prompts[i0:i0 + bs]
        zb = torch.from_numpy(z_batch_np[i0:i0 + bs].reshape(-1, 4, 64, 64)).to(device=pipe.device, dtype=torch.float16)
        out = pipe(prompt=ps, latents=zb, num_inference_steps=steps, guidance_scale=cfg).images
        imgs.extend(out)
    return imgs


@torch.no_grad()
def sd21_ddim_invert_batch(pipe, inv_sched, pil_list, steps=50, bs=10):
    pipe.scheduler = inv_sched
    inv_sched.set_timesteps(steps, device=pipe.device)
    # Cache empty prompt embedding for bs=1
    tok1 = pipe.tokenizer([''], padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
    emb1 = pipe.text_encoder(tok1.input_ids.to(pipe.device))[0].to(dtype=torch.float16)
    outs = []
    for i0 in range(0, len(pil_list), bs):
        sub = pil_list[i0:i0 + bs]
        B = len(sub)
        arr = np.stack([np.asarray(im.resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0 for im in sub])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=pipe.device, dtype=torch.float16)
        latents = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
        emb = emb1.expand(B, -1, -1)
        for t in inv_sched.timesteps:
            noise_pred = pipe.unet(latents, t, encoder_hidden_states=emb).sample
            latents = inv_sched.step(noise_pred, t, latents).prev_sample
        outs.append(latents.float().cpu().numpy().reshape(B, -1))
    return np.concatenate(outs, 0)


@torch.no_grad()
def sd21_regen_diff_batch(pipe, gen_sched, pil_list, noise_step=60, seed_base=77700, bs=10):
    """Diffusion regeneration removal attack (WAVES/Tripwire-WM Regen-Diff: noise to t and denoise unconditionally)."""
    pipe.scheduler = gen_sched
    gen_sched.set_timesteps(50, device=pipe.device)
    # Find nearest timestep to noise_step (e.g. 60/1000 or 100/1000)
    ts = gen_sched.timesteps
    idx_start = int(torch.argmin(torch.abs(ts - noise_step)).item())
    t_start = ts[idx_start]
    run_ts = ts[idx_start:]

    tok1 = pipe.tokenizer([''], padding='max_length', max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors='pt')
    emb1 = pipe.text_encoder(tok1.input_ids.to(pipe.device))[0].to(dtype=torch.float16)

    imgs = []
    for i0 in range(0, len(pil_list), bs):
        sub = pil_list[i0:i0 + bs]
        B = len(sub)
        arr = np.stack([np.asarray(im.resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0 for im in sub])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=pipe.device, dtype=torch.float16)
        z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
        gen = torch.Generator(device=pipe.device).manual_seed(seed_base + i0)
        noise = torch.randn(z0.shape, generator=gen, device=pipe.device, dtype=torch.float16)
        latents = gen_sched.add_noise(z0, noise, t_start.expand(B))
        emb = emb1.expand(B, -1, -1)
        for t in run_ts:
            noise_pred = pipe.unet(latents, t, encoder_hidden_states=emb).sample
            latents = gen_sched.step(noise_pred, t, latents).prev_sample
        dec = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
        dec = ((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().round().astype(np.uint8)
        for k in range(B):
            imgs.append(Image.fromarray(dec[k]))
    return imgs


def main():
    t_start = time.time()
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
    print(f"=== Server 196 GPU-0 Exp 1: N={N} prompts (10 COCO + 10 SDP) x {len(ARMS)} arms ===", flush=True)

    codecs = {a['name']: FastSCLPolarCodec(N=a['M'], msg_bits=a['h_bits'], crc_bits=24, design_llr=0.5, list_size=8) for a in ARMS}
    P_sscd_64 = make_orth_proj(512, 64, PROJ_SEED + 1)
    P_clip_64 = make_orth_proj(512, 64, PROJ_SEED + 3)
    P_quad_16 = [make_orth_proj(512, 16, PROJ_SEED + 10 + q) for q in range(4)]

    # Build keys & reference latents
    rng_sign = np.random.default_rng(20261202)
    sigmas = np.stack([rng_sign.choice([-1.0, 1.0], size=16384).astype(np.float64) for _ in range(N)])
    mag_refs, pis, perms = [], [], []
    for i in range(N):
        mr, pi, pm = keyed_prng_streams(i, KEY_BYTES, d=16384)
        mag_refs.append(mr); pis.append(pi); perms.append(pm)
    mag_refs = np.stack(mag_refs)
    pis = np.stack(pis)
    perms = np.stack(perms)
    z_refs = sigmas * mag_refs
    z_sibs = np.stack([np.random.default_rng(90000 + i).normal(size=16384) for i in range(N)])

    # Load SD 2.1 + SSCD + CLIP simultaneously (RTX 3090 24GB easily fits all ~4.5GB!)
    pipe, gen_sched, inv_sched = build_sd21(device)
    sscd = torch.jit.load(SSCD_PATH, map_location=device).eval()
    clip_model = torch.jit.load(CLIP_PATH, map_location=device).eval()
    import lpips
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    print(f"Models loaded in {time.time()-t_start:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 1. Generate Draft-50, Draft-15, and Siblings in batches of 10
    def gen_or_load(tag, prompt_list, z_mat, steps=50):
        paths = [img_dir / f'p{i:02d}_{tag}.png' for i in range(N)]
        if all(p.exists() for p in paths):
            return [Image.open(p).convert('RGB') for p in paths]
        imgs = sd21_generate_batch(pipe, gen_sched, prompt_list, z_mat, steps=steps, bs=10)
        for p, im in zip(paths, imgs):
            im.save(p)
        return imgs

    draft50_imgs = gen_or_load('draft50', prompts, z_refs, steps=50)
    draft15_imgs = gen_or_load('draft15', prompts, z_refs, steps=15)
    sib_imgs     = gen_or_load('sibling', prompts, z_sibs, steps=50)
    print(f"Draft50 + Draft15 + Siblings ready ({time.time()-t_start:.1f}s)", flush=True)

    d50_s, d50_c, d50_q = extract_features_batch(draft50_imgs, sscd, clip_model, device)
    d15_s, d15_c, d15_q = extract_features_batch(draft15_imgs, sscd, clip_model, device)
    sib_s, sib_c, sib_q = extract_features_batch(sib_imgs,     sscd, clip_model, device)

    # Pre-extract 100 real COCO photos for Natural Null distribution
    null_paths = sorted(COCO_NULL_DIR.glob('*.png'))[:100]
    if not null_paths:
        null_paths = sorted(COCO_NULL_DIR.glob('*.jpg'))[:100]
    null_imgs = [Image.open(p).convert('RGB') for p in null_paths]
    null_s, null_c, null_q = extract_features_batch(null_imgs, sscd, clip_model, device)
    null_inv_file = inv_dir / 'null100_inv.npy'
    if null_inv_file.exists():
        null_z_hats = np.load(null_inv_file)
    else:
        null_z_hats = sd21_ddim_invert_batch(pipe, inv_sched, null_imgs, steps=50, bs=10).astype(np.float16)
        np.save(null_inv_file, null_z_hats)
    print(f"Natural Null ({len(null_imgs)} real COCO photos) features + DDIM inversions ready ({time.time()-t_start:.1f}s)", flush=True)

    @torch.no_grad()
    def calc_lpips(im1, im2):
        t1 = torch.from_numpy(np.asarray(im1.resize((512, 512)), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
        t2 = torch.from_numpy(np.asarray(im2.resize((512, 512)), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
        return float(lpips_fn(t1, t2).item())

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

    summary = {
        'n_prompts': N,
        'n_coco': 10,
        'n_sdp': 10,
        'n_null_real_coco': len(null_imgs),
        'draft15_vs_draft50': {
            'mean_sscd': float(np.mean([np.dot(d15_s[i], d50_s[i]) for i in range(N)])),
            'mean_lpips': float(np.mean([calc_lpips(draft15_imgs[i], draft50_imgs[i]) for i in range(N)])),
        },
        'arms': {},
    }

    dist_keys = ['jpeg70', 'jpeg25', 'blur3', 'blur6', 'noise001', 'noise005', 'median7', 'resize05', 'bright2', 'erasing25', 'regen_s60']
    all_views = ['clean'] + dist_keys + ['local20', 'reprompt_cross', 'scrub', 'reflect05']

    for arm in ARMS:
        aname = arm['name']
        codec = codecs[aname]
        h_bits = arm['h_bits']
        t_arm = time.time()
        print(f"\n==================== ARM: {aname} (M={arm['M']}, h={h_bits}) ====================", flush=True)

        # Build committed bits from draft50 (and check draft15 compatibility too!)
        h_commits_50 = [make_commit_bits(d50_s[i], d50_q[i], h_bits) for i in range(N)]
        h_commits_15 = [make_commit_bits(d15_s[i], d15_q[i], h_bits) for i in range(N)]
        z_wms = []
        cos_zs = []
        for i in range(N):
            cw = codec.encode(h_commits_50[i])
            mag_out, _ = embed_arm(mag_refs[i], pis[i], perms[i], cw, arm['mode'], arm['M'])
            zw = sigmas[i] * mag_out
            z_wms.append(zw)
            cos_zs.append(float(np.dot(z_refs[i], zw) / (np.linalg.norm(z_refs[i]) * np.linalg.norm(zw))))
        z_wms = np.stack(z_wms)

        # Generate Pass 2 released images (ZERO steering!)
        rel_imgs = gen_or_load(f'{aname}_rel', prompts, z_wms, steps=50)

        # Invert clean rel_imgs (also used as attacker's stolen latent!)
        clean_inv_f = inv_dir / f'{aname}_clean.npy'
        if clean_inv_f.exists():
            z_hat_clean = np.load(clean_inv_f).astype(np.float64)
        else:
            z_hat_clean = sd21_ddim_invert_batch(pipe, inv_sched, rel_imgs, steps=50, bs=10)
            np.save(clean_inv_f, z_hat_clean.astype(np.float16))

        # Generate Live Attacks in batches of 10: reprompt_cross, scrub, reflect05
        rep_imgs = gen_or_load(f'{aname}_reprompt_cross', cross_targets, z_hat_clean, steps=50)
        z_scrubs, z_refls = [], []
        for i in range(N):
            rng_adv = np.random.default_rng(50000 + i)
            z_scrubs.append(np.sign(z_hat_clean[i]) * np.abs(rng_adv.normal(size=16384)))
            med_est = float(np.median(np.abs(z_hat_clean[i]))) / 0.67448975
            norm_mag = np.clip(np.abs(z_hat_clean[i]) / max(med_est, 1e-4), 1e-6, 5.5)
            fmask = rng_adv.random(16384) < 0.5
            z_refls.append(np.sign(z_hat_clean[i]) * np.where(fmask, quantile_flip(norm_mag, K=1), norm_mag))
        scr_imgs = gen_or_load(f'{aname}_scrub', cross_targets, np.stack(z_scrubs), steps=50)
        rfl_imgs = gen_or_load(f'{aname}_reflect05', cross_targets, np.stack(z_refls), steps=50)

        # Generate Regen-Diff (s=60/1000) removal attack
        reg_paths = [img_dir / f'p{i:02d}_{aname}_regen60.png' for i in range(N)]
        if all(p.exists() for p in reg_paths):
            reg_imgs = [Image.open(p).convert('RGB') for p in reg_paths]
        else:
            reg_imgs = sd21_regen_diff_batch(pipe, gen_sched, rel_imgs, noise_step=60, seed_base=77700, bs=10)
            for p, im in zip(reg_paths, reg_imgs):
                im.save(p)

        # Build all 10 PIL distortions + local20 per prompt
        per_view_imgs = {k: [] for k in all_views}
        for i in range(N):
            dists = apply_distortions(rel_imgs[i], seed=10000 + i)
            per_view_imgs['clean'].append(rel_imgs[i])
            for dk, dim in dists.items():
                per_view_imgs[dk].append(dim)
            per_view_imgs['regen_s60'].append(reg_imgs[i])
            per_view_imgs['local20'].append(apply_local_swap(rel_imgs[i], sib_imgs[i], area_frac=0.20))
            per_view_imgs['reprompt_cross'].append(rep_imgs[i])
            per_view_imgs['scrub'].append(scr_imgs[i])
            per_view_imgs['reflect05'].append(rfl_imgs[i])

        # Batched DDIM inversion for every view (excluding clean already inverted)
        z_hats_by_view = {'clean': z_hat_clean}
        for v in all_views:
            if v == 'clean':
                continue
            vf = inv_dir / f'{aname}_{v}.npy'
            if vf.exists():
                z_hats_by_view[v] = np.load(vf).astype(np.float64)
            else:
                zh = sd21_ddim_invert_batch(pipe, inv_sched, per_view_imgs[v], steps=50, bs=10)
                np.save(vf, zh.astype(np.float16))
                z_hats_by_view[v] = zh

        # Extract features & score every view + Pass1->Pass2 + Same-Prompt Imprint + Null-100!
        rel_s, rel_c, rel_q = extract_features_batch(rel_imgs, sscd, clip_model, device)
        p12_lpips_50 = [calc_lpips(draft50_imgs[i], rel_imgs[i]) for i in range(N)]
        p12_lpips_15 = [calc_lpips(draft15_imgs[i], rel_imgs[i]) for i in range(N)]
        p12_sscd_50  = [float(np.dot(d50_s[i], rel_s[i])) for i in range(N)]
        p12_sscd_15  = [float(np.dot(d15_s[i], rel_s[i])) for i in range(N)]
        p12_clip_50  = [float(np.dot(d50_c[i], rel_c[i])) for i in range(N)]
        p12_qmin_50  = [float(np.min([np.dot(d50_q[i, q], rel_q[i, q]) for q in range(4)])) for i in range(N)]
        sib_sscd     = [float(np.dot(d50_s[i], sib_s[i])) for i in range(N)]
        sib_clip     = [float(np.dot(d50_c[i], sib_c[i])) for i in range(N)]
        sib_lpips    = [calc_lpips(rel_imgs[i], sib_imgs[i]) for i in range(N)]

        # Natural Null-100 feature scores (100 real COCO photos vs 20 commitments = 2,000 pairs!)
        null_asym64 = []
        null_qmin = []
        null_ecc_fp = 0
        for i in range(N):
            h_true = h_commits_50[i]
            for ni in range(len(null_imgs)):
                null_asym64.append(score_asym64(h_true[:64], null_s[ni]))
                if h_bits == 128:
                    qm, _ = score_quad(h_true, null_q[ni])
                    null_qmin.append(qm)
        # Also test Polar ECC false-decode on 100 real unwatermarked COCO photos (even if sign-layer hypothetically misfired!)
        for ni in range(len(null_imgs)):
            ii = ni % N
            llrs_n, *_ = extract_arm(null_z_hats[ni].astype(np.float64), sigmas[ii], mag_refs[ii], pis[ii], perms[ii], arm['mode'], arm['M'])
            hd_n, _ = codec.decode(llrs_n)
            if hd_n is not None:
                null_ecc_fp += 1

        # Calibrate clean 1% Null-FAR and 0.1% Null-FAR thresholds from the 2,000 disjoint real-COCO pairs!
        tau_asym_1pct  = float(np.quantile(null_asym64, 0.99))
        tau_asym_01pct = float(np.quantile(null_asym64, 0.999))
        tau_asym_0pct  = float(np.max(null_asym64))

        arm_res = {
            'mode': arm['mode'], 'M': arm['M'], 'h_bits': h_bits,
            'mean_latent_cos': float(np.mean(cos_zs)),
            'pass1_vs_pass2': {
                'lpips_d50_mean': float(np.mean(p12_lpips_50)),
                'lpips_d15_mean': float(np.mean(p12_lpips_15)),
                'sscd_d50_mean':  float(np.mean(p12_sscd_50)),
                'sscd_d50_min':   float(np.min(p12_sscd_50)),
                'sscd_d15_mean':  float(np.mean(p12_sscd_15)),
                'clip_d50_mean':  float(np.mean(p12_clip_50)),
                'qmin_d50_mean':  float(np.mean(p12_qmin_50)),
                'sib_sscd_mean':  float(np.mean(sib_sscd)),
                'sib_sscd_max':   float(np.max(sib_sscd)),
                'sib_clip_mean':  float(np.mean(sib_clip)),
                'sib_lpips_mean': float(np.mean(sib_lpips)),
            },
            'null_2000_real_coco': {
                'ecc_fp_of_100': null_ecc_fp,
                'asym64_mean': float(np.mean(null_asym64)),
                'asym64_q99':  tau_asym_1pct,
                'asym64_q999': tau_asym_01pct,
                'asym64_max':  tau_asym_0pct,
                'qmin_q99':    float(np.quantile(null_qmin, 0.99)) if null_qmin else None,
            },
            'views': {},
        }

        print(f"  cos_z={np.mean(cos_zs):.4f} | P1->P2 LPIPS={np.mean(p12_lpips_50):.3f} (d15:{np.mean(p12_lpips_15):.3f}) | "
              f"SSCD={np.mean(p12_sscd_50):.3f}(min {np.min(p12_sscd_50):.3f}) vs Sib={np.mean(sib_sscd):.3f}(max {np.max(sib_sscd):.3f}) | "
              f"CLIP={np.mean(p12_clip_50):.3f} vs Sib={np.mean(sib_clip):.3f} | Null2k q99={tau_asym_1pct:.3f} q999={tau_asym_01pct:.3f} ECC_FP={null_ecc_fp}/100", flush=True)

        for v in all_views + ['same_prompt_imprint']:
            if v == 'same_prompt_imprint':
                vs, vc, vq = sib_s, sib_c, sib_q
                z_mat = z_hat_clean
            else:
                vs, vc, vq = extract_features_batch(per_view_imgs[v], sscd, clip_model, device)
                z_mat = z_hats_by_view[v]

            ecc_ok = 0; ecc_raw = 0; ecc_wrong = 0
            acc_q99 = 0; alert_q99 = 0; unv_q99 = 0
            acc_q999 = 0; alert_q999 = 0
            acc_d15_q99 = 0
            s_accs, snrs, Ts, a64s, a64_d15s, qmins, qmeans = [], [], [], [], [], [], []
            for i in range(N):
                h_true = h_commits_50[i]
                zh = z_mat[i]
                raw_sgn = np.where(zh >= 0, 1.0, -1.0)
                s_accs.append(float(np.mean(raw_sgn == sigmas[i])))
                llrs, _, _, snr, T_s = extract_arm(zh, sigmas[i], mag_refs[i], pis[i], perms[i], arm['mode'], arm['M'])
                hd, _ = codec.decode(llrs)
                llrs_r, *_ = extract_arm(zh, raw_sgn, mag_refs[i], pis[i], perms[i], arm['mode'], arm['M'])
                hd_r, _ = codec.decode(llrs_r)

                ok_flag = False
                if hd is not None:
                    if np.array_equal(hd, h_true):
                        ecc_ok += 1; ok_flag = True
                    else:
                        ecc_wrong += 1
                if hd_r is not None and np.array_equal(hd_r, h_true):
                    ecc_raw += 1

                sc = score_asym64(hd[:64] if hd is not None else h_true[:64], vs[i])
                sc_d15 = score_asym64(h_commits_15[i][:64], vs[i])
                a64s.append(sc); a64_d15s.append(sc_d15)
                snrs.append(snr); Ts.append(T_s)
                if h_bits == 128:
                    qm, qmn = score_quad(hd if hd is not None else h_true, vq[i])
                    qmins.append(qm); qmeans.append(qmn)

                # Four-way verdict (at 1% Null-FAR & 0.1% Null-FAR) with z_T = 4.0 reference-field check
                if hd is None:
                    if T_s < 4.0:
                        alert_q99 += 1; alert_q999 += 1
                    else:
                        unv_q99 += 1
                else:
                    if sc >= tau_asym_1pct:
                        acc_q99 += 1
                    else:
                        alert_q99 += 1
                    if sc >= tau_asym_01pct:
                        acc_q999 += 1
                    else:
                        alert_q999 += 1
                    if sc_d15 >= tau_asym_1pct:
                        acc_d15_q99 += 1

            arm_res['views'][v] = {
                'ecc_ok': ecc_ok, 'ecc_ok_rawsign': ecc_raw, 'ecc_wrong': ecc_wrong,
                'sign_acc_mean': float(np.mean(s_accs)),
                'snr_mean': float(np.mean(snrs)),
                'T_mean': float(np.mean(Ts)), 'T_min': float(np.min(Ts)), 'T_max': float(np.max(Ts)),
                'asym64_mean': float(np.mean(a64s)), 'asym64_min': float(np.min(a64s)), 'asym64_max': float(np.max(a64s)),
                'asym64_d15_mean': float(np.mean(a64_d15s)),
                'verdict_q99':  {'accept': acc_q99,  'alert_forged': alert_q99,  'unverified': unv_q99},
                'verdict_q999': {'accept': acc_q999, 'alert_forged': alert_q999, 'unverified': unv_q99},
                'accept_d15_q99': acc_d15_q99,
                'qmin_mean': float(np.mean(qmins)) if qmins else None,
                'qmean_mean': float(np.mean(qmeans)) if qmeans else None,
                'asym64_all': [round(float(x), 4) for x in a64s],
                'qmin_all': [round(float(x), 4) for x in qmins] if qmins else None,
            }
            q_str = f" | qmin={np.mean(qmins):.3f}" if qmins else ""
            print(f"    {v:20s} | ECC={ecc_ok:2d}/{N}(raw={ecc_raw:2d},w={ecc_wrong}) | sgn={np.mean(s_accs):.3f} | SNR={np.mean(snrs):.2f} | "
                  f"T={np.mean(Ts):5.1f}[{np.min(Ts):4.1f}] | a64={np.mean(a64s):.3f} | @1%Null: Acc={acc_q99:2d} Forg={alert_q99:2d} Unv={unv_q99:2d} | @0.1%: Acc={acc_q999:2d}{q_str}", flush=True)

        summary['arms'][aname] = arm_res
        print(f"  Arm {aname} finished in {time.time()-t_arm:.1f}s", flush=True)

    # Save visual comparison montage (3 COCO + 3 SDP across all 5 arms + draft + sibling)
    vis_indices = [0, 1, 7, 10, 11, 14]
    tile = 256
    cols = 7
    canvas = Image.new('RGB', (cols * tile, len(vis_indices) * tile), (255, 255, 255))
    for r, idx in enumerate(vis_indices):
        row_paths = [
            img_dir / f'p{idx:02d}_draft50.png',
            img_dir / f'p{idx:02d}_tripwire_full_128_rel.png',
            img_dir / f'p{idx:02d}_tail_sparse_2048_128_rel.png',
            img_dir / f'p{idx:02d}_tail_sparse_1024_rel.png',
            img_dir / f'p{idx:02d}_random_sparse_4096_rel.png',
            img_dir / f'p{idx:02d}_random_sparse_2048_rel.png',
            img_dir / f'p{idx:02d}_sibling.png',
        ]
        for c, rp in enumerate(row_paths):
            canvas.paste(Image.open(rp).convert('RGB').resize((tile, tile), Image.BICUBIC), (c * tile, r * tile))
    canvas.save(OUT_DIR / 'exp1_196_montage.jpg', quality=92)

    out_json = OUT_DIR / 'exp1_196_summary.json'
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"\nALL DONE in {time.time()-t_start:.1f}s -> {out_json}", flush=True)


if __name__ == '__main__':
    main()
