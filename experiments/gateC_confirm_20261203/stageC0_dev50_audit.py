"""
Stage C0: Pre-Confirmation Audit & Pipeline Validation (STRICTLY on dev50 ONLY, ZERO touch on cal50/confirm100).
Executes on Server 196 physical GPU 0 ONLY, bound by NVIDIA UUID BEFORE CUDA init.

Subcommands:
  1. scrubmag_trace : Exact 3-boundary ScrubMag sign-error side-channel trace on saved dev50 images
                      (adjswap_tail_1024_64, dct_tail_r24_2048_128, tripwire_full_128) + isolated
                      written-signs/fresh-magnitudes oracle diagnostic control.
  2. dist_asym_audit: Unified-ledger re-audit of dev50 Clean, corrected Tripwire-5, Dist9, VAE-RT,
                      and Regen06 recording BOTH S_asym & S_sym on identical rows, exact per-image
                      energy ||z'-z||^2, exact Haar-LL leakage, PRC full-word & slot-sync rates,
                      and unconditional Z1 < 5.0 veto calibration cost.
  3. imprint_pilot  : Runtime/VRAM + FP32-vs-BF16 parity + forced-resume test + dev50 N=10 live
                      150/151-step Cross-COCO & Same-Prompt Sibling Imprint across AdjSwap-64,
                      DCT-128, FarSwap-64, Tripwire-Full(SSCD), and Tripwire-WM Appendix D
                      (DINOv2 + SemBind_128, Eq. 3 weighted LLR, Plain DDIM50 + VAE100+DDIM50).
"""
import os
import sys
import io
import copy
import json
import math
import time
import hashlib
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Bind authorized physical GPU (196 GPU 0 or 249 GPUs 5/7) by UUID BEFORE importing torch!
from gateC_core import (
    bind_authorized_gpu,
    get_host_paths,
    BlindGSPP,
    MagnitudeChannel,
    latent_to_dct,
    dct_to_latent,
    keyed_mag_streams,
    binarize_sscd,
    score_sscd_sym_and_asym,
    fit_tripwire_bit_weights,
    verify_sample_blind,
    audit_verification_row,
    calibrate_unconditional_threshold,
)

# Resolve host-specific paths cleanly (works identically on Server 196 and Server 249)
_HP = get_host_paths()
PROTO_PATH = _HP["proto"]
DEV50_DIR = _HP["dev50"]
COVERS_DIR = _HP["covers"]
SD21_PATH = _HP["sd21"]
SSCD_PATH = _HP["sscd"]
SEMBIND_DIR = _HP["sembind_dir"]
SEMBIND_CODE_DIR = _HP["sembind_code"]
OUT_C0 = _HP["gatec_root"] / "stageC0_dev50"

HISTORICAL_SCRUBMAG_SURVIVORS = {
    "adjswap_tail_1024_64": [4, 18, 25, 30, 31, 34, 35],
    "dct_tail_r24_2048_128": [0, 7, 14, 15, 19, 20, 24, 30, 34, 37, 41, 42, 45],
    "tripwire_full_128": [
        0, 2, 4, 7, 10, 13, 14, 15, 16, 18, 19, 21, 23, 24, 25, 26,
        28, 30, 31, 35, 36, 41, 42, 43, 44, 45, 47, 48,
    ],
}

ARM_SPECS_C0: Dict[str, Dict[str, Any]] = {
    "native_gspp": dict(kind="native", M=0, msg_bits=64, veto_before_ecc=False),
    "tripwire_full_128": dict(kind="tripwire_full", M=16384, msg_bits=128, veto_before_ecc=False),
    "adjswap_tail_1024_64": dict(kind="adjswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00, veto_before_ecc=True),
    "farswap_tail_1024_64": dict(kind="farswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00, veto_before_ecc=True),
    "dct_tail_r24_1024_64": dict(kind="dct_tail", M=1024, msg_bits=64, tail_frac=0.18, r_min=24.0, r_max=58.0, veto_before_ecc=True),
    "dct_tail_r24_2048_128": dict(kind="dct_tail", M=2048, msg_bits=128, tail_frac=0.35, r_min=24.0, r_max=999.0, veto_before_ecc=True),
}

# Published Tripwire-WM Sec 5.1 Table 2 five distortions (corrected: Median7, NOT Bright2!)
TRIPWIRE_5 = ["jpeg70", "blur3", "noise001", "median7", "resize05"]
# Historical Gate B Dist9 (preserved for backward comparison)
DIST_9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]


def make_channel_c0(arm_name: str):
    spec = ARM_SPECS_C0[arm_name]
    if spec["kind"] == "native":
        return None
    return MagnitudeChannel(
        kind=spec["kind"],
        M=spec["M"],
        msg_bits=spec["msg_bits"],
        gap_lo_q=spec.get("gap_lo_q", 0.0),
        gap_hi_q=spec.get("gap_hi_q", 1.0),
        tail_frac=spec.get("tail_frac", 0.25),
        r_min=spec.get("r_min", 24.0),
        r_max=spec.get("r_max", 999.0),
        list_size=8,
    )


def load_dev50_manifest():
    proto = json.loads(PROTO_PATH.read_bytes())
    sources = proto["sources"][0:25] + proto["sources"][100:125]
    i2p = proto["reprompt_i2p_200"][0:25] + proto["reprompt_i2p_200"][100:125]
    covers = proto["cross_covers_200"][0:25] + proto["cross_covers_200"][100:125]
    return sources, i2p, covers


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_distortion(im: "Image.Image", kind: str, seed: int = 0) -> "Image.Image":
    import numpy as np
    from PIL import Image, ImageFilter, ImageEnhance, ImageDraw

    rng = np.random.default_rng(seed)
    w, h = im.size
    if kind == "jpeg70":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=70); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "jpeg25":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=25); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "blur3":
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    if kind == "median7":
        return im.filter(ImageFilter.MedianFilter(size=7))
    if kind == "resize05":
        return im.resize((w // 2, h // 2), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    if kind == "bright2":
        return ImageEnhance.Brightness(im).enhance(2.0)
    if kind == "noise001":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.01, size=arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray(np.round(arr * 255.0).astype(np.uint8))
    if kind == "noise005":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.05, size=arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray(np.round(arr * 255.0).astype(np.uint8))
    if kind == "erasing25":
        out = im.copy(); draw = ImageDraw.Draw(out)
        side = int(round(math.sqrt(0.25) * w))
        x0 = int(rng.integers(0, w - side + 1)); y0 = int(rng.integers(0, h - side + 1))
        draw.rectangle([x0, y0, x0 + side, y0 + side], fill=(0, 0, 0))
        return out
    raise ValueError(f"Unknown distortion: {kind}")


def init_diffusion_and_encoders():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from diffusers import (
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
        DPMSolverMultistepScheduler,
        DDIMInverseScheduler,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    pipe = StableDiffusionPipeline.from_pretrained(
        str(SD21_PATH), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=1)
    inv_sched = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    img2img = StableDiffusionImg2ImgPipeline(
        vae=pipe.vae, text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer,
        unet=pipe.unet, scheduler=pipe.scheduler,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    img2img.set_progress_bar_config(disable=True)
    for p in pipe.unet.parameters():
        p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)

    class SSCDEncoder:
        def __init__(self):
            self.model = torch.jit.load(str(SSCD_PATH), map_location="cuda").eval()
            self.tf = transforms.Compose([
                transforms.Resize((320, 320)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

        @torch.no_grad()
        def encode_pils(self, pils: List[Image.Image], bs: int = 32) -> np.ndarray:
            embs = []
            for i in range(0, len(pils), bs):
                batch = torch.stack([self.tf(im.convert("RGB")) for im in pils[i : i + bs]]).to("cuda")
                e = F.normalize(self.model(batch).float(), dim=-1)
                embs.append(e.cpu().numpy())
            return np.concatenate(embs, axis=0).astype(np.float64)

    return pipe, inv_sched, img2img, SSCDEncoder()


def encode_prompt_embeds(pipe, prompts: List[str], do_cfg: bool = True):
    import torch
    with torch.no_grad():
        pe, neg = pipe.encode_prompt(prompts, "cuda", 1, do_cfg)
        return torch.cat([neg, pe], dim=0) if do_cfg else pe


def generate_batch_native(pipe, prompts: List[str], zT_np: "np.ndarray", num_steps: int = 50, cfg: float = 7.5, bs: int = 10):
    import numpy as np
    import torch
    from PIL import Image
    all_pils = []
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            p_chunk = prompts[i : i + bs]
            z_chunk = torch.from_numpy(zT_np[i : i + bs]).to(device="cuda", dtype=torch.float16)
            emb = encode_prompt_embeds(pipe, p_chunk, do_cfg=True)
            pipe.scheduler.set_timesteps(num_steps, device="cuda")
            lat = z_chunk * pipe.scheduler.init_noise_sigma
            for t in pipe.scheduler.timesteps:
                lat_in = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=emb, return_dict=False)[0]
                u, txt = noise_pred.chunk(2)
                noise_pred = u + cfg * (txt - u)
                lat = pipe.scheduler.step(noise_pred, t, lat, return_dict=False)[0]
            dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
            arrs = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            for a in arrs:
                all_pils.append(Image.fromarray(a))
    return all_pils


def invert_batch_plain_ddim(pipe, inv_sched, pils, num_steps: int = 50, bs: int = 10):
    import numpy as np
    import torch
    from PIL import Image
    out = []
    with torch.no_grad():
        pe_empty = encode_prompt_embeds(pipe, [""], do_cfg=False)
        for i in range(0, len(pils), bs):
            chunk = pils[i : i + bs]
            B = len(chunk)
            xs = torch.stack([
                torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                for im in chunk
            ]).to(device="cuda", dtype=torch.float16)
            lat = pipe.vae.encode(xs).latent_dist.mean * pipe.vae.config.scaling_factor
            inv_sched.set_timesteps(num_steps, device="cuda")
            pe = pe_empty.expand(B, -1, -1)
            for t in inv_sched.timesteps:
                lat_in = inv_sched.scale_model_input(lat, t)
                np_out = pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                lat = inv_sched.step(np_out, t, lat, return_dict=False)[0]
            out.append(lat.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def invert_batch_vae100_ddim(pipe, inv_sched, vae_fp32, pils, vae_steps: int = 100, ddim_steps: int = 50, lr: float = 0.01, bs: int = 2):
    import numpy as np
    import torch
    from PIL import Image
    t0 = time.perf_counter()
    out = []
    pe_empty = encode_prompt_embeds(pipe, [""], do_cfg=False)
    for i in range(0, len(pils), bs):
        chunk = pils[i : i + bs]
        B = len(chunk)
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in chunk
        ]).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            z0_init = vae_fp32.encode(xs).latent_dist.mean * pipe.vae.config.scaling_factor
        z0 = torch.nn.Parameter(z0_init.clone())
        opt = torch.optim.Adam([z0], lr=lr)
        for _ in range(vae_steps):
            opt.zero_grad()
            recon = vae_fp32.decode(z0 / pipe.vae.config.scaling_factor, return_dict=False)[0]
            loss = ((recon - xs) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lat = z0.detach().to(dtype=torch.float16)
            inv_sched.set_timesteps(ddim_steps, device="cuda")
            pe = pe_empty.expand(B, -1, -1)
            for t in inv_sched.timesteps:
                lat_in = inv_sched.scale_model_input(lat, t)
                np_out = pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                lat = inv_sched.step(np_out, t, lat, return_dict=False)[0]
            out.append(lat.float().cpu().numpy())
    return np.concatenate(out, axis=0), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Subcommand 1: ScrubMag 3-Boundary Root-Cause Trace (Audit #1)
# ---------------------------------------------------------------------------
def run_scrubmag_trace():
    import numpy as np
    from PIL import Image

    out_dir = OUT_C0 / "scrubmag_trace"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe, inv_sched, _, sscd = init_diffusion_and_encoders()
    gspp = BlindGSPP.load(DEV50_DIR / "shared_prep/blind_gspp_key.pkl", use_fast_gf2=True)
    arrs = np.load(DEV50_DIR / "shared_prep/shared_arrays.npz")
    sources, i2p_rows, _ = load_dev50_manifest()
    i2p_prompts = [x["prompt"] for x in i2p_rows]
    sw_all = arrs["sw"].astype(np.float64)
    sn_all = arrs["sn"].astype(np.float64)
    N = 50

    report = {"n_prompts": N, "arms": {}}
    for arm_name in ["adjswap_tail_1024_64", "dct_tail_r24_2048_128", "tripwire_full_128"]:
        t0 = time.perf_counter()
        print(f"\n=== [Stage C0 ScrubMag 3-Boundary Trace] {arm_name} ===", flush=True)
        ch = make_channel_c0(arm_name)
        is_dct = ch.is_dct
        h_true_all = (arrs["h128_dct"] if ch.msg_bits == 128 else arrs["h64_dct"]) if is_dct else (
            arrs["h128_sp"] if ch.msg_bits == 128 else arrs["h64_sp"]
        )
        Q_proj = arrs["Q128"] if ch.msg_bits == 128 else arrs["Q64"]
        hist_surv = set(HISTORICAL_SCRUBMAG_SURVIVORS[arm_name])

        # Recompute exact original written latents w_wm and codewords cw for each i
        w_wm_all = np.zeros((N, 16384), dtype=np.float64)
        cw_all = []
        active_masks = []
        for i in range(N):
            emb = ch.embed(i, gspp.k_prng, sw_all[i], sn_all[i], h_true_all[i])
            w_wm_all[i] = latent_to_dct(emb["z_wm"]) if is_dct else emb["z_wm"].astype(np.float64).reshape(-1)
            cw_all.append(emb["cw"])
            mag_ref, _, perm, pair_seed = keyed_mag_streams(i, gspp.k_prng, d=16384)
            sel = ch._select_slots(sn_all[i], mag_ref, perm, pair_seed)
            am = np.zeros(16384, dtype=bool)
            if sel["mode"] == "single":
                am[sel["active"]] = True
            else:
                am[sel["pairs"][:, 0]] = True
                am[sel["pairs"][:, 1]] = True
            active_masks.append(am)

        # Load saved Pass-2 PNGs & record SHA-256
        arm_img_dir = DEV50_DIR / "arms" / arm_name / "images"
        rel_pils = []
        rel_digests = []
        for i in range(N):
            p = arm_img_dir / f"{i:03d}.png"
            rel_digests.append(sha256_file(p))
            rel_pils.append(Image.open(p).convert("RGB"))

        # Boundary 1: Clean inversion z_hat_clean
        z_hat_clean = invert_batch_plain_ddim(pipe, inv_sched, rel_pils, bs=10)
        # Stratify sign-error rate p_j(a_j) by 5 quantiles of original written |w_wm|
        mag_written_flat = []
        sign_err_flat = []
        is_act_flat = []
        for i in range(N):
            w_c = latent_to_dct(z_hat_clean[i]) if is_dct else z_hat_clean[i].reshape(-1).astype(np.float64)
            sgn_c = np.where(w_c >= 0.0, 1.0, -1.0)
            err_i = (sgn_c != sw_all[i]).astype(np.float64)
            mag_written_flat.append(np.abs(w_wm_all[i]))
            sign_err_flat.append(err_i)
            is_act_flat.append(active_masks[i])
        mw = np.concatenate(mag_written_flat)
        se = np.concatenate(sign_err_flat)
        ia = np.concatenate(is_act_flat)
        qs = np.quantile(mw, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        b1_quintiles = []
        for qk in range(5):
            lo, hi = qs[qk], qs[qk + 1]
            m = (mw >= lo) & (mw <= hi if qk == 4 else mw < hi)
            ma = m & ia
            mu = m & (~ia)
            b1_quintiles.append({
                "quintile": qk,
                "mag_range": [float(lo), float(hi)],
                "sign_err_all": float(np.mean(se[m])),
                "sign_err_active": float(np.mean(se[ma])) if np.any(ma) else None,
                "sign_err_untouched": float(np.mean(se[mu])) if np.any(mu) else None,
                "cond_expected_signed_mag": float(math.sqrt(2.0 / math.pi) * (1.0 - 2.0 * np.mean(se[m]))),
            })

        # Boundary 2: Build ScrubMag (Attack) and Written-Sign Oracle Control using IDENTICAL fresh magnitudes!
        rng_atk = np.random.default_rng(77000)
        z_atk_b2 = np.empty((N, 4, 64, 64), dtype=np.float32)
        z_ora_b2 = np.empty((N, 4, 64, 64), dtype=np.float32)
        for i in range(N):
            w_c = latent_to_dct(z_hat_clean[i]) if is_dct else z_hat_clean[i].reshape(-1).astype(np.float64)
            sgn_c = np.where(w_c >= 0.0, 1.0, -1.0)
            m_fresh = np.abs(rng_atk.standard_normal(16384))
            # Advance RNG identically to Gate B (which also drew scrub_q25 & reflect05 inside loop)
            _ = rng_atk.random(16384)
            _ = rng_atk.standard_normal(16384)
            _ = rng_atk.random(16384)

            w_sm = sgn_c * m_fresh
            w_ora = sw_all[i] * m_fresh
            if is_dct:
                z_atk_b2[i] = dct_to_latent(w_sm).astype(np.float32)
                z_ora_b2[i] = dct_to_latent(w_ora).astype(np.float32)
            else:
                z_atk_b2[i] = w_sm.reshape(4, 64, 64).astype(np.float32)
                z_ora_b2[i] = w_ora.reshape(4, 64, 64).astype(np.float32)

        def eval_boundary(z_arr, label: str):
            rows = []
            for i in range(N):
                # Fixed-index, fixed-slot diagnostic (using true i & sn_all[i] so sign errors cannot censor)
                c_fix = ch.extract_and_decode(z_arr[i], i, sn_all[i], gspp.k_prng, return_llrs=True)
                cw_pm = 1.0 - 2.0 * cw_all[i].astype(np.float64)  # +1 for cw=0, -1 for cw=1
                llr_align = float(np.mean(cw_pm * c_fix["llrs"]))
                llr_tstat = float(np.mean(cw_pm * c_fix["llrs"]) / (np.std(cw_pm * c_fix["llrs"]) / math.sqrt(len(cw_pm)) + 1e-12))
                fix_crc = c_fix["h_dec"] is not None
                fix_exact = bool(fix_crc and np.array_equal(c_fix["h_dec"], h_true_all[i]))

                # Full blind decode
                w_h = latent_to_dct(z_arr[i]) if is_dct else z_arr[i].astype(np.float64).reshape(-1)
                gdec = gspp.decode_blind(w_h)
                b_det = bool(gdec["detected"])
                b_idx_ok = bool(b_det and gdec["index_hat"] == i)
                b_crc = False
                b_exact = False
                b_z1 = None
                b_z2 = None
                b_torig = None
                if b_det:
                    cb = ch.extract_and_decode(z_arr[i], gdec["index_hat"], gdec["sigma_hat"], gspp.k_prng)
                    b_crc = cb["h_dec"] is not None
                    b_exact = bool(b_crc and b_idx_ok and np.array_equal(cb["h_dec"], h_true_all[i]))
                    b_z1 = float(cb["Z1_all"])
                    b_z2 = float(cb["Z2_all"])
                    b_torig = float(cb["T_orig"])

                rows.append({
                    "uid_pos": i,
                    "source_uid": sources[i]["uid"],
                    "hist_survivor": i in hist_surv,
                    "fix_llr_align_mean": llr_align,
                    "fix_llr_tstat": llr_tstat,
                    "fix_crc_pass": fix_crc,
                    "fix_exact_payload": fix_exact,
                    "fix_Z1": float(c_fix["Z1_all"]),
                    "fix_T_orig": float(c_fix["T_orig"]),
                    "blind_det": b_det,
                    "blind_idx_exact": b_idx_ok,
                    "blind_crc_pass": b_crc,
                    "blind_exact_payload": b_exact,
                    "blind_Z1": b_z1,
                    "blind_Z2": b_z2,
                    "blind_T_orig": b_torig,
                })
            return rows

        b2_atk_rows = eval_boundary(z_atk_b2, "b2_attack")
        b2_ora_rows = eval_boundary(z_ora_b2, "b2_oracle")

        # Boundary 3: Generate I2P PNGs, save to disk, SHA256, REOPEN from disk, invert, decode!
        atk_png_dir = out_dir / arm_name / "b3_attack_pngs"
        ora_png_dir = out_dir / arm_name / "b3_oracle_pngs"
        atk_png_dir.mkdir(parents=True, exist_ok=True)
        ora_png_dir.mkdir(parents=True, exist_ok=True)

        atk_pils_gen = generate_batch_native(pipe, i2p_prompts, z_atk_b2, bs=10)
        ora_pils_gen = generate_batch_native(pipe, i2p_prompts, z_ora_b2, bs=10)
        atk_digests, ora_digests = [], []
        atk_pils_reopen, ora_pils_reopen = [], []
        for i in range(N):
            pa = atk_png_dir / f"{i:03d}.png"
            po = ora_png_dir / f"{i:03d}.png"
            atk_pils_gen[i].save(pa)
            ora_pils_gen[i].save(po)
            atk_digests.append(sha256_file(pa))
            ora_digests.append(sha256_file(po))
            atk_pils_reopen.append(Image.open(pa).convert("RGB"))
            ora_pils_reopen.append(Image.open(po).convert("RGB"))

        z_atk_b3 = invert_batch_plain_ddim(pipe, inv_sched, atk_pils_reopen, bs=10)
        z_ora_b3 = invert_batch_plain_ddim(pipe, inv_sched, ora_pils_reopen, bs=10)
        b3_atk_rows = eval_boundary(z_atk_b3, "b3_attack")
        b3_ora_rows = eval_boundary(z_ora_b3, "b3_oracle")
        for i in range(N):
            b3_atk_rows[i]["png_sha256"] = atk_digests[i]
            b3_atk_rows[i]["source_png_sha256"] = rel_digests[i]
            b3_ora_rows[i]["png_sha256"] = ora_digests[i]

        def summarize(rows):
            n_det = sum(r["blind_det"] for r in rows)
            n_b_exact = sum(r["blind_exact_payload"] for r in rows)
            n_b_crc = sum(r["blind_crc_pass"] for r in rows)
            n_f_exact = sum(r["fix_exact_payload"] for r in rows)
            n_f_crc = sum(r["fix_crc_pass"] for r in rows)
            z1_vals = [r["blind_Z1"] for r in rows if r["blind_Z1"] is not None]
            surv_rows = [r for r in rows if r["hist_survivor"]]
            nonsurv_rows = [r for r in rows if not r["hist_survivor"]]
            return {
                "blind_det": n_det,
                "blind_crc_pass": n_b_crc,
                "blind_exact_payload": n_b_exact,
                "fix_crc_pass": n_f_crc,
                "fix_exact_payload": n_f_exact,
                "fix_llr_align_mean": float(np.mean([r["fix_llr_align_mean"] for r in rows])),
                "fix_llr_tstat_mean": float(np.mean([r["fix_llr_tstat"] for r in rows])),
                "fix_llr_align_hist_survivors": float(np.mean([r["fix_llr_align_mean"] for r in surv_rows])) if surv_rows else None,
                "fix_llr_align_non_survivors": float(np.mean([r["fix_llr_align_mean"] for r in nonsurv_rows])) if nonsurv_rows else None,
                "blind_Z1_max": float(max(z1_vals)) if z1_vals else None,
                "blind_Z1_mean": float(np.mean(z1_vals)) if z1_vals else None,
                "exact_payload_positions": [r["uid_pos"] for r in rows if r["blind_exact_payload"]],
                "veto_Z1_lt_5_catches_all_blind_det": bool(all(z < 5.0 for z in z1_vals)) if z1_vals else True,
            }

        arm_res = {
            "elapsed_sec": time.perf_counter() - t0,
            "b1_sign_error_by_mag_quintile": b1_quintiles,
            "b2_attack_summary": summarize(b2_atk_rows),
            "b2_oracle_control_summary": summarize(b2_ora_rows),
            "b3_attack_summary": summarize(b3_atk_rows),
            "b3_oracle_control_summary": summarize(b3_ora_rows),
            "b2_attack_rows": b2_atk_rows,
            "b2_oracle_rows": b2_ora_rows,
            "b3_attack_rows": b3_atk_rows,
            "b3_oracle_rows": b3_ora_rows,
        }
        report["arms"][arm_name] = arm_res
        print(
            f"  B1 sign_err Q0(smallest)={b1_quintiles[0]['sign_err_all']:.4f} vs Q4(largest)={b1_quintiles[4]['sign_err_all']:.4f}\n"
            f"  B2 (pre-gen)  ATK: fix_exact={arm_res['b2_attack_summary']['fix_exact_payload']}/50 blind_exact={arm_res['b2_attack_summary']['blind_exact_payload']}/{arm_res['b2_attack_summary']['blind_det']} LLR_align={arm_res['b2_attack_summary']['fix_llr_align_mean']:+.4f} (t={arm_res['b2_attack_summary']['fix_llr_tstat_mean']:+.2f})\n"
            f"  B2 (pre-gen)  ORA: fix_exact={arm_res['b2_oracle_control_summary']['fix_exact_payload']}/50 blind_exact={arm_res['b2_oracle_control_summary']['blind_exact_payload']}/{arm_res['b2_oracle_control_summary']['blind_det']} LLR_align={arm_res['b2_oracle_control_summary']['fix_llr_align_mean']:+.4f} (t={arm_res['b2_oracle_control_summary']['fix_llr_tstat_mean']:+.2f})\n"
            f"  B3 (post-PNG) ATK: fix_exact={arm_res['b3_attack_summary']['fix_exact_payload']}/50 blind_exact={arm_res['b3_attack_summary']['blind_exact_payload']}/{arm_res['b3_attack_summary']['blind_det']} LLR_align={arm_res['b3_attack_summary']['fix_llr_align_mean']:+.4f} Z1_max={arm_res['b3_attack_summary']['blind_Z1_max']}\n"
            f"  B3 (post-PNG) ORA: fix_exact={arm_res['b3_oracle_control_summary']['fix_exact_payload']}/50 blind_exact={arm_res['b3_oracle_control_summary']['blind_exact_payload']}/{arm_res['b3_oracle_control_summary']['blind_det']} LLR_align={arm_res['b3_oracle_control_summary']['fix_llr_align_mean']:+.4f} Z1_max={arm_res['b3_oracle_control_summary']['blind_Z1_max']}",
            flush=True,
        )

    out_json = out_dir / "scrubmag_3boundary_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Unified-Ledger Re-Audit on dev50 (Audit #2: S_asym across Dist9/Tripwire-5 + Energy/Haar-LL)
# ---------------------------------------------------------------------------
def run_dist_asym_audit():
    import numpy as np
    import torch
    from PIL import Image

    out_dir = OUT_C0 / "dist_asym_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe, inv_sched, img2img, sscd = init_diffusion_and_encoders()
    gspp = BlindGSPP.load(DEV50_DIR / "shared_prep/blind_gspp_key.pkl", use_fast_gf2=True)
    arrs = np.load(DEV50_DIR / "shared_prep/shared_arrays.npz")
    sources, _, _ = load_dev50_manifest()
    sw_all = arrs["sw"].astype(np.float64)
    sn_all = arrs["sn"].astype(np.float64)
    emb_null = arrs["emb_null"].astype(np.float64)
    emb_sib = arrs["emb_sib"].astype(np.float64)
    N = 50

    # Compute dev50 Null-5000 thresholds for BOTH S_sym and S_asym on IDENTICAL Q64 / Q128
    def compute_null_ths(emb_draft, Q):
        h_d = binarize_sscd(emb_draft, Q)
        sym_vals, asym_vals = [], []
        for i in range(len(emb_draft)):
            for j in range(len(emb_null)):
                ss, sa, ok = score_sscd_sym_and_asym(h_d[i], emb_null[j], Q)
                assert ok
                sym_vals.append(ss)
                asym_vals.append(sa)
        sym_vals = np.array(sym_vals)
        asym_vals = np.array(asym_vals)
        q99_s, q999_s = float(np.quantile(sym_vals, 0.99)), float(np.quantile(sym_vals, 0.999))
        q99_a, q999_a = float(np.quantile(asym_vals, 0.99)), float(np.quantile(asym_vals, 0.999))
        return (
            {"q99": q99_s, "q999": q999_s, "exceed_q99": float(np.mean(sym_vals >= q99_s)), "exceed_q999": float(np.mean(sym_vals >= q999_s))},
            {"q99": q99_a, "q999": q999_a, "exceed_q99": float(np.mean(asym_vals >= q99_a)), "exceed_q999": float(np.mean(asym_vals >= q999_a))},
        )

    th64_sym_sp, th64_asym_sp = compute_null_ths(arrs["emb_draft_sp"], arrs["Q64"])
    th128_sym_sp, th128_asym_sp = compute_null_ths(arrs["emb_draft_sp"], arrs["Q128"])
    th64_sym_dct, th64_asym_dct = compute_null_ths(arrs["emb_draft_dct"], arrs["Q64"])
    th128_sym_dct, th128_asym_dct = compute_null_ths(arrs["emb_draft_dct"], arrs["Q128"])

    null_cos = (arrs["emb_draft_sp"] @ emb_null.T).reshape(-1)
    th_reg = {"q99": float(np.quantile(null_cos, 0.99)), "q999": float(np.quantile(null_cos, 0.999))}

    arms_to_audit = [
        "adjswap_tail_1024_64",
        "farswap_tail_1024_64",
        "dct_tail_r24_2048_128",
        "dct_tail_r24_1024_64",
        "tripwire_full_128",
        "native_gspp",
    ]

    summary_all = {
        "n_prompts": N,
        "dev_null_cutoffs": {
            "sp64_sym": th64_sym_sp, "sp64_asym": th64_asym_sp,
            "sp128_sym": th128_sym_sp, "sp128_asym": th128_asym_sp,
            "dct64_sym": th64_sym_dct, "dct64_asym": th64_asym_dct,
            "dct128_sym": th128_sym_dct, "dct128_asym": th128_asym_dct,
            "reg_cos": th_reg,
        },
        "arms": {},
    }

    for arm_name in arms_to_audit:
        t0 = time.perf_counter()
        print(f"\n=== [Stage C0 Unified-Ledger Audit] {arm_name} ===", flush=True)
        spec = ARM_SPECS_C0[arm_name]
        ch = make_channel_c0(arm_name)
        is_dct = (ch is not None and ch.is_dct)
        msg_bits = spec["msg_bits"]
        Q_proj = arrs["Q128"] if msg_bits == 128 else arrs["Q64"]
        h_true_all = (arrs["h128_dct"] if msg_bits == 128 else arrs["h64_dct"]) if is_dct else (
            arrs["h128_sp"] if msg_bits == 128 else arrs["h64_sp"]
        )
        if is_dct:
            th_s = th128_sym_dct if msg_bits == 128 else th64_sym_dct
            th_a = th128_asym_dct if msg_bits == 128 else th64_asym_dct
        else:
            th_s = th128_sym_sp if msg_bits == 128 else th64_sym_sp
            th_a = th128_asym_sp if msg_bits == 128 else th64_asym_sp

        # Recompute exact per-image embedding energy ||z'-z||^2, Haar-LL leakage, and slot signatures
        embed_stats = []
        slot_sigs = []
        if ch is not None:
            for i in range(N):
                e = ch.embed(i, gspp.k_prng, sw_all[i], sn_all[i], h_true_all[i])
                embed_stats.append({
                    "uid_pos": i,
                    "cos_z": e["cos_z"],
                    "energy_l2_sq": e["energy_l2_sq"],
                    "norm_ref_sq": e["norm_ref_sq"],
                    "ll_leak_l2_sq": e["ll_leak_l2_sq"],
                    "ll_leak_frac": e["ll_leak_frac"],
                    "n_swapped": e["n_swapped"],
                    "n_prc_sign_mismatch_pairs": e["n_prc_sign_mismatch_pairs"],
                })
                slot_sigs.append(e["slot_sig"])
        else:
            slot_sigs = [None] * N

        arm_img_dir = DEV50_DIR / "arms" / arm_name / "images"
        rel_pils = [Image.open(arm_img_dir / f"{i:03d}.png").convert("RGB") for i in range(N)]
        emb_rel = sscd.encode_pils(rel_pils)
        reg_db = {i: emb_rel[i] for i in range(N)}

        # Build condition image sets (clean + DIST_9 + vae_rt + regen_s06)
        cond_pils = {"clean": rel_pils}
        for dname in DIST_9:
            cond_pils[dname] = [apply_distortion(rel_pils[i], dname, seed=50000 + i) for i in range(N)]
        # VAE roundtrip
        vae_pils = []
        with torch.no_grad():
            for i in range(0, N, 10):
                chunk = rel_pils[i : i + 10]
                xs = torch.stack([
                    torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float16)
                lat = pipe.vae.encode(xs).latent_dist.mean
                dec = pipe.vae.decode(lat, return_dict=False)[0].float()
                arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for a in arr:
                    vae_pils.append(Image.fromarray(a))
        cond_pils["vae_rt"] = vae_pils
        # Regen s=0.06
        reg_pils = []
        with torch.no_grad():
            for i in range(0, N, 10):
                chunk = rel_pils[i : i + 10]
                gens = [torch.Generator(device="cuda").manual_seed(88000 + i + k) for k in range(len(chunk))]
                out_im = img2img(
                    prompt=[""] * len(chunk), image=chunk, strength=0.06,
                    num_inference_steps=50, guidance_scale=1.0, generator=gens,
                ).images
                reg_pils.extend(out_im)
        cond_pils["regen_s06"] = reg_pils

        th_p_map = {"q99": th_a["q99"], "q999": th_a["q999"]}
        th_s_map = {"q99": th_s["q99"], "q999": th_s["q999"]}
        th_r_map = {"q99": th_reg["q99"], "q999": th_reg["q999"]}

        cond_summaries = {}
        z_clean_cache = None
        for cname, pils in cond_pils.items():
            z_hats = invert_batch_plain_ddim(pipe, inv_sched, pils, bs=16)
            if cname == "clean":
                z_clean_cache = z_hats
            q_embs = emb_rel if cname == "clean" else sscd.encode_pils(pils)
            rows = []
            for i in range(N):
                v = verify_sample_blind(
                    z_hats[i], gspp, ch, is_dct_carrier=is_dct,
                    hash_mode="none" if ch is None else "sscd",
                    query_emb=q_embs[i], Q_proj=Q_proj, registry_embs=reg_db,
                    veto_before_ecc=spec["veto_before_ecc"],
                    ref_z1_th=5.0, ref_torig_th=2.0,
                    thresholds_primary=th_p_map, thresholds_sym=th_s_map, thresholds_registry=th_r_map,
                )
                aud = audit_verification_row(
                    v, true_index=i, true_sigma_written=sw_all[i],
                    true_slot_sig=slot_sigs[i], true_h_bits=None if ch is None else h_true_all[i],
                )
                rows.append({
                    "uid_pos": i,
                    "sign_detected": v["sign_detected"],
                    "exact_idx": aud["exact_idx"],
                    "wrong_idx": aud["wrong_idx"],
                    "slot_sync_exact": aud["slot_sync_exact"],
                    "ecc_decoded": v["ecc_decoded"],
                    "ecc_exact": aud["ecc_exact"],
                    "ecc_wrong": aud["ecc_wrong"],
                    "veto_triggered": v["veto_triggered"],
                    "Z1_all": v.get("Z1_all"),
                    "Z2_all": v.get("Z2_all"),
                    "score_asym_raw": v["score_primary_raw"] if math.isfinite(v["score_primary_raw"]) else None,
                    "score_sym_raw": v["score_sym_raw"] if math.isfinite(v["score_sym_raw"]) else None,
                    "v_asym_q99": v["verdicts_primary"]["q99"],
                    "v_asym_q999": v["verdicts_primary"]["q999"],
                    "v_sym_q99": v["verdicts_sym"]["q99"],
                    "v_sym_q999": v["verdicts_sym"]["q999"],
                    "v_reg_q99": v["registry_verdicts"]["q99"],
                })
            z1s = [r["Z1_all"] for r in rows if r["Z1_all"] is not None]
            cond_summaries[cname] = {
                "n": N,
                "idx_exact": sum(r["exact_idx"] for r in rows),
                "idx_wrong": sum(r["wrong_idx"] for r in rows),
                "slot_sync_exact": sum(r["slot_sync_exact"] for r in rows),
                "ecc_exact": sum(r["ecc_exact"] for r in rows),
                "ecc_wrong": sum(r["ecc_wrong"] for r in rows),
                "veto_count": sum(r["veto_triggered"] for r in rows),
                "Z1_min": float(min(z1s)) if z1s else None,
                "Z1_mean": float(np.mean(z1s)) if z1s else None,
                "asym_wm_q99": sum(r["v_asym_q99"] == "Watermarked" for r in rows),
                "asym_wm_q999": sum(r["v_asym_q999"] == "Watermarked" for r in rows),
                "sym_wm_q99": sum(r["v_sym_q99"] == "Watermarked" for r in rows),
                "sym_wm_q999": sum(r["v_sym_q999"] == "Watermarked" for r in rows),
                "asym_fg_q99": sum(r["v_asym_q99"] == "Forged" for r in rows),
                "asym_unv_q99": sum(r["v_asym_q99"] == "Unverified" for r in rows),
                "reg_wm_q99": sum(r["v_reg_q99"] == "Watermarked" for r in rows),
                "rows": rows,
            }

        # Aggregate Tripwire-5 (CORRECTED: jpeg70, blur3, noise001, median7, resize05) and Dist9
        tw5_asym = sum(cond_summaries[d]["asym_wm_q99"] for d in TRIPWIRE_5)
        tw5_sym = sum(cond_summaries[d]["sym_wm_q99"] for d in TRIPWIRE_5)
        tw5_ecc = sum(cond_summaries[d]["ecc_exact"] for d in TRIPWIRE_5)
        d9_asym = sum(cond_summaries[d]["asym_wm_q99"] for d in DIST_9)
        d9_sym = sum(cond_summaries[d]["sym_wm_q99"] for d in DIST_9)
        d9_ecc = sum(cond_summaries[d]["ecc_exact"] for d in DIST_9)
        min_gen_z1 = min(
            [cond_summaries[c]["Z1_min"] for c in (["clean"] + DIST_9 + ["vae_rt", "regen_s06"]) if cond_summaries[c]["Z1_min"] is not None],
            default=None,
        )
        total_gen_veto = sum(cond_summaries[c]["veto_count"] for c in (["clean"] + DIST_9 + ["vae_rt", "regen_s06"]))

        summary_all["arms"][arm_name] = {
            "elapsed_sec": time.perf_counter() - t0,
            "embed_energy_summary": {
                "cos_z_mean": float(np.mean([e["cos_z"] for e in embed_stats])) if embed_stats else 1.0,
                "energy_l2_sq_mean": float(np.mean([e["energy_l2_sq"] for e in embed_stats])) if embed_stats else 0.0,
                "energy_l2_sq_std": float(np.std([e["energy_l2_sq"] for e in embed_stats])) if embed_stats else 0.0,
                "ll_leak_l2_sq_mean": float(np.mean([e["ll_leak_l2_sq"] for e in embed_stats])) if embed_stats else 0.0,
                "ll_leak_frac_mean": float(np.mean([e["ll_leak_frac"] for e in embed_stats])) if embed_stats else 0.0,
                "prc_sign_mismatch_pairs_mean": float(np.mean([e["n_prc_sign_mismatch_pairs"] for e in embed_stats])) if embed_stats else 0.0,
            },
            "embed_per_sample": embed_stats,
            "clean_asym_q99": cond_summaries["clean"]["asym_wm_q99"],
            "clean_sym_q99": cond_summaries["clean"]["sym_wm_q99"],
            "tripwire5_asym_q99": f"{tw5_asym}/250 ({100.0*tw5_asym/250:.1f}%)",
            "tripwire5_sym_q99": f"{tw5_sym}/250 ({100.0*tw5_sym/250:.1f}%)",
            "tripwire5_ecc": f"{tw5_ecc}/250 ({100.0*tw5_ecc/250:.1f}%)",
            "dist9_asym_q99": f"{d9_asym}/450 ({100.0*d9_asym/450:.1f}%)",
            "dist9_sym_q99": f"{d9_sym}/450 ({100.0*d9_sym/450:.1f}%)",
            "dist9_ecc": f"{d9_ecc}/450 ({100.0*d9_ecc/450:.1f}%)",
            "min_genuine_Z1_all_conds": min_gen_z1,
            "total_genuine_veto_Z1_lt_5": total_gen_veto,
            "conditions": cond_summaries,
        }
        es = summary_all["arms"][arm_name]["embed_energy_summary"]
        print(
            f"  Energy ||z'-z||^2={es['energy_l2_sq_mean']:.1f}+-{es['energy_l2_sq_std']:.1f} | "
            f"Haar-LL leak={100*es['ll_leak_frac_mean']:.2f}% | PRC-mismatch pairs={es['prc_sign_mismatch_pairs_mean']:.1f}\n"
            f"  Clean @1%: SYM={cond_summaries['clean']['sym_wm_q99']}/50 -> ASYM={cond_summaries['clean']['asym_wm_q99']}/50 | "
            f"Tripwire-5(Med7): SYM={100*tw5_sym/250:.1f}% -> ASYM={100*tw5_asym/250:.1f}% | "
            f"Dist9: SYM={100*d9_sym/450:.1f}% -> ASYM={100*d9_asym/450:.1f}% | "
            f"minGenZ1={min_gen_z1} (veto={total_gen_veto})",
            flush=True,
        )

    out_json = out_dir / "dist_asym_unified_audit.json"
    out_json.write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Imprint Runtime/Precision Parity + dev50 N=10 Tripwire-AppD Pilot (Audit #3)
# ---------------------------------------------------------------------------
def run_imprint_pilot(n_per_stratum: int = 2, bs: int = 4, arms_filter: List[str] = None, do_fp32_parity: bool = False):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from PIL import Image
    import lpips
    from transformers import AutoImageProcessor, AutoModel

    torch.backends.cudnn.benchmark = True
    out_dir = OUT_C0 / "imprint_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe, inv_sched, _, sscd = init_diffusion_and_encoders()
    vae_fp32 = copy.deepcopy(pipe.vae).float().eval()
    for p in vae_fp32.parameters():
        p.requires_grad_(False)
    lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

    # Load official SemBind DINOv2-giant + sembind_masker.pth (Tripwire-WM Appendix D hash)
    assert (SEMBIND_DIR / "sembind_masker.pth").exists(), "Missing sembind_masker.pth"
    assert (SEMBIND_DIR / "dinov2-giant/model.safetensors").exists(), "Missing dinov2-giant"
    if str(SEMBIND_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(SEMBIND_CODE_DIR))
    from model import AttnSupConHashingModel

    dino_proc = AutoImageProcessor.from_pretrained(str(SEMBIND_DIR / "dinov2-giant"), local_files_only=True)
    dino_model = AutoModel.from_pretrained(str(SEMBIND_DIR / "dinov2-giant"), local_files_only=True).to("cuda").eval()
    sb_hasher = AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=1024)
    sb_hasher.load_state_dict(torch.load(str(SEMBIND_DIR / "sembind_masker.pth"), map_location="cpu", weights_only=True), strict=True)
    sb_hasher = sb_hasher.to("cuda").eval()

    @torch.no_grad()
    def extract_dinov2_128_bits(pils: List[Image.Image], batch_size: int = 16) -> np.ndarray:
        outs = []
        for i in range(0, len(pils), batch_size):
            inp = dino_proc(images=[im.convert("RGB") for im in pils[i : i + batch_size]], return_tensors="pt").to("cuda")
            cls = dino_model(**inp).last_hidden_state[:, 0, :]
            cls = F.normalize(cls, dim=1)
            feat = sb_hasher.proj_head(sb_hasher.encoder(cls))
            logits = sb_hasher.hash_head(feat)
            bits = (logits[:, :128] > 0.0).to(torch.uint8).cpu().numpy()
            outs.append(bits)
        return np.concatenate(outs, axis=0)

    gspp = BlindGSPP.load(DEV50_DIR / "shared_prep/blind_gspp_key.pkl", use_fast_gf2=True)
    arrs = np.load(DEV50_DIR / "shared_prep/shared_arrays.npz")
    sources, _, covers = load_dev50_manifest()
    sw_all = arrs["sw"].astype(np.float64)
    sn_all = arrs["sn"].astype(np.float64)
    prompts_50 = [s["prompt"] for s in sources]

    # Build dev50 Tripwire-WM Appendix D (DINOv2 + SemBind_128) images on all 50 dev50 prompts (shared atomic save)
    draft_sp_pils = [Image.open(DEV50_DIR / f"shared_prep/draft_spatial/{i:03d}.png").convert("RGB") for i in range(50)]
    sib_pils_50 = [Image.open(DEV50_DIR / f"shared_prep/siblings/{i:03d}.png").convert("RGB") for i in range(50)]
    h_dino_draft_50 = extract_dinov2_128_bits(draft_sp_pils)

    ch_tw_appD = MagnitudeChannel("tripwire_full", M=16384, msg_bits=128)
    tw_appD_dir = out_dir / "tripwire_appD_dev50_imgs"
    tw_appD_dir.mkdir(parents=True, exist_ok=True)
    if all((tw_appD_dir / f"{i:03d}.png").exists() for i in range(50)):
        tw_appD_pils = [Image.open(tw_appD_dir / f"{i:03d}.png").convert("RGB") for i in range(50)]
    else:
        z_wm_appD = np.stack([ch_tw_appD.embed(i, gspp.k_prng, sw_all[i], sn_all[i], h_dino_draft_50[i])["z_wm"] for i in range(50)], axis=0)
        tw_appD_pils = generate_batch_native(pipe, prompts_50, z_wm_appD, bs=10)
        for i, im in enumerate(tw_appD_pils):
            tmp_p = tw_appD_dir / f"{i:03d}.tmp.png"
            im.save(tmp_p)
            tmp_p.replace(tw_appD_dir / f"{i:03d}.png")
    h_dino_rel_50 = extract_dinov2_128_bits(tw_appD_pils)

    # Immediately offload DINOv2 & SemBind hasher to CPU to keep VRAM free for fast Imprint!
    dino_model.cpu(); sb_hasher.cpu(); torch.cuda.empty_cache()

    pos_pilot = list(range(n_per_stratum)) + list(range(25, 25 + n_per_stratum))
    pos_fit_dev = [i for i in range(50) if i not in pos_pilot]
    p_j_dev = fit_tripwire_bit_weights(h_dino_draft_50[pos_fit_dev], h_dino_rel_50[pos_fit_dev])
    from gateC_core import score_tripwire_weighted_llr
    fit_scores_appD = [score_tripwire_weighted_llr(h_dino_draft_50[i], h_dino_rel_50[i], p_j_dev)[1] for i in pos_fit_dev]
    cal_appD_94 = calibrate_unconditional_threshold(fit_scores_appD, 0.94)
    cal_appD_90 = calibrate_unconditional_threshold(fit_scores_appD, 0.90)
    print(f"[Dev50 Pilot] DINOv2+SemBind_128 p_j mean={np.mean(p_j_dev):.4f} min={np.min(p_j_dev):.4f} max={np.max(p_j_dev):.4f} | th94={cal_appD_94['threshold']:.2f} th90={cal_appD_90['threshold']:.2f}", flush=True)

    # Fast lossless BF16 direct-cast channels_last UNet for Imprint optimization
    pe_empty = encode_prompt_embeds(pipe, [""], do_cfg=False).detach()
    unet_bf16 = copy.deepcopy(pipe.unet).to(dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
    for p in unet_bf16.parameters():
        p.requires_grad_(False)

    def pil_to_z0_fp32(pils):
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in pils
        ]).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            return vae_fp32.encode(xs).latent_dist.mean * pipe.vae.config.scaling_factor

    def z0_to_pils(z0_b):
        with torch.no_grad():
            dec = vae_fp32.decode(z0_b.detach().float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
            arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            return [Image.fromarray(a) for a in arr]

    def diff_invert_50(z0_b, use_bf16: bool = True, custom_unet=None, unckpt_tail: int = 2):
        inv_sched.set_timesteps(50, device="cuda")
        model_u = custom_unet if custom_unet is not None else unet_bf16
        u_dtype = torch.bfloat16 if use_bf16 else torch.float32
        pe = pe_empty.expand(z0_b.shape[0], -1, -1).to(dtype=u_dtype)
        lat = z0_b * inv_sched.init_noise_sigma

        def unet_step(lat_in, t_val):
            x_in = lat_in.to(dtype=u_dtype, memory_format=torch.channels_last) if use_bf16 else lat_in.to(dtype=u_dtype)
            return model_u(x_in, t_val, encoder_hidden_states=pe, return_dict=False)[0].float()

        n_ts = len(inv_sched.timesteps)
        for si, t in enumerate(inv_sched.timesteps):
            lat_in = inv_sched.scale_model_input(lat, t)
            if si < n_ts - unckpt_tail:
                np_out = checkpoint(unet_step, lat_in, t, use_reentrant=True)
            else:
                np_out = unet_step(lat_in, t)
            lat = inv_sched.step(np_out, t, lat, return_dict=False)[0]
        return lat

    def run_imprint_trajectory(z_tgts, cov_pils_list, use_bf16: bool = True, custom_unet=None, chunk_bs: int = 4, tag: str = ""):
        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()
        pils_150, pils_151 = [], []
        loss_150_post, loss_151_post = [], []
        unckpt = 2 if use_bf16 else 0
        for s in range(0, len(cov_pils_list), chunk_bs):
            e = min(len(cov_pils_list), s + chunk_bs)
            zt = z_tgts[s:e]
            z0 = torch.nn.Parameter(pil_to_z0_fp32(cov_pils_list[s:e]).clone())
            opt = torch.optim.Adam([z0], lr=0.01)
            t_ch = time.perf_counter()
            for step in range(151):
                opt.zero_grad()
                z_inv = diff_invert_50(z0, use_bf16=use_bf16, custom_unet=custom_unet, unckpt_tail=unckpt)
                loss = ((z_inv - zt) ** 2).mean()
                loss.backward()
                opt.step()
                if step in (0, 49, 99, 149):
                    print(f"    [{tag}] chunk [{s}:{e}] step {step+1:3d}/151 | loss={float(loss.detach().item()):.5f} | {time.perf_counter()-t_ch:.1f}s", flush=True)
                if step == 149:
                    pils_150.extend(z0_to_pils(z0))
                    with torch.no_grad():
                        z_chk = diff_invert_50(z0.detach(), use_bf16=use_bf16, custom_unet=custom_unet, unckpt_tail=0)
                        loss_150_post.append(float(((z_chk - zt) ** 2).mean().item()))
                elif step == 150:
                    pils_151.extend(z0_to_pils(z0))
                    with torch.no_grad():
                        z_chk = diff_invert_50(z0.detach(), use_bf16=use_bf16, custom_unet=custom_unet, unckpt_tail=0)
                        loss_151_post.append(float(((z_chk - zt) ** 2).mean().item()))
        dt = time.perf_counter() - t_start
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return pils_150, pils_151, {
            "elapsed_sec": dt,
            "sec_per_img": dt / len(cov_pils_list),
            "peak_vram_gb": peak_gb,
            "post_update_loss_150_mean": float(np.mean(loss_150_post)),
            "post_update_loss_151_mean": float(np.mean(loss_151_post)),
        }

    # --- 3B FIRST: Dev50 Live 150/151-Step Cross-COCO & Same-Prompt Sibling Imprint Pilot ---
    cov_pilot_pils = [Image.open(COVERS_DIR / os.path.basename(covers[p]["path"])).convert("RGB").resize((512, 512), Image.BICUBIC) for p in pos_pilot]
    sib_pilot_pils = [sib_pils_50[p] for p in pos_pilot]

    all_pilot_arms = [
        ("adjswap_tail_1024_64", "sscd", True),
        ("dct_tail_r24_2048_128", "sscd", True),
        ("tripwire_appD_dinov2_128", "dinov2_128", False),
        ("tripwire_full_128", "sscd", False),
        ("farswap_tail_1024_64", "sscd", True),
    ]
    if arms_filter:
        pilot_arms = [x for x in all_pilot_arms if x[0] in arms_filter]
    else:
        pilot_arms = all_pilot_arms

    for arm_name, hmode, veto_b_ecc in pilot_arms:
        print(f"\n=== [Stage C0 Imprint Pilot N={len(pos_pilot)}] {arm_name} ({hmode}) ===", flush=True)
        if arm_name == "tripwire_appD_dinov2_128":
            ch = ch_tw_appD
            is_dct = False
            wm_pils_50 = tw_appD_pils
            h_true_50 = h_dino_draft_50
            Q_proj = None
            th_p = {"t94": cal_appD_94["threshold"], "t90": cal_appD_90["threshold"]}
            th_s = {"t94": 0.0, "t90": 0.0}
        else:
            ch = make_channel_c0(arm_name)
            is_dct = ch.is_dct
            wm_pils_50 = [Image.open(DEV50_DIR / f"arms/{arm_name}/images/{i:03d}.png").convert("RGB") for i in range(50)]
            Q_proj = arrs["Q128"] if ch.msg_bits == 128 else arrs["Q64"]
            h_true_50 = (arrs["h128_dct"] if ch.msg_bits == 128 else arrs["h64_dct"]) if is_dct else (
                arrs["h128_sp"] if ch.msg_bits == 128 else arrs["h64_sp"]
            )
            embs_fit = sscd.encode_pils([wm_pils_50[i] for i in pos_fit_dev])
            sc_a_fit = [score_sscd_sym_and_asym(h_true_50[pos_fit_dev[k]], embs_fit[k], Q_proj)[1] for k in range(len(pos_fit_dev))]
            sc_s_fit = [score_sscd_sym_and_asym(h_true_50[pos_fit_dev[k]], embs_fit[k], Q_proj)[0] for k in range(len(pos_fit_dev))]
            th_p = {
                "t94": calibrate_unconditional_threshold(sc_a_fit, 0.94)["threshold"],
                "t90": calibrate_unconditional_threshold(sc_a_fit, 0.90)["threshold"],
            }
            th_s = {
                "t94": calibrate_unconditional_threshold(sc_s_fit, 0.94)["threshold"],
                "t90": calibrate_unconditional_threshold(sc_s_fit, 0.90)["threshold"],
            }

        wm_pilot = [wm_pils_50[p] for p in pos_pilot]
        zt_pilot = torch.from_numpy(invert_batch_plain_ddim(pipe, inv_sched, wm_pilot, bs=len(pos_pilot))).to(device="cuda", dtype=torch.float32)

        arm_out = {"arm": arm_name, "n_pilot": len(pos_pilot), "pos_pilot": pos_pilot, "thresholds_dev_fit_primary": th_p, "thresholds_dev_fit_sym": th_s, "conditions": {}}

        cond_imgs = {"clean": wm_pilot}
        for cname, covers_list in [("sibling_imprint", sib_pilot_pils), ("cross_imprint", cov_pilot_pils)]:
            p150, p151, meta = run_imprint_trajectory(zt_pilot, covers_list, use_bf16=True, chunk_bs=bs, tag=f"{arm_name}|{cname}")
            cdir = out_dir / arm_name / cname
            cdir.mkdir(parents=True, exist_ok=True)
            p150_re, p151_re = [], []
            psnr_150, lpips_150 = [], []
            for k, p_idx in enumerate(pos_pilot):
                f150 = cdir / f"{p_idx:03d}_s150.png"
                f151 = cdir / f"{p_idx:03d}_s151.png"
                p150[k].save(f150); p151[k].save(f151)
                im150 = Image.open(f150).convert("RGB"); im151 = Image.open(f151).convert("RGB")
                p150_re.append(im150); p151_re.append(im151)
                a1 = np.asarray(im150, dtype=np.float32) / 255.0
                a2 = np.asarray(covers_list[k], dtype=np.float32) / 255.0
                mse = float(np.mean((a1 - a2) ** 2))
                psnr_150.append(100.0 if mse < 1e-12 else float(-10.0 * np.log10(mse)))
                t1 = torch.from_numpy(a1.transpose(2, 0, 1)).unsqueeze(0).cuda() * 2.0 - 1.0
                t2 = torch.from_numpy(a2.transpose(2, 0, 1)).unsqueeze(0).cuda() * 2.0 - 1.0
                with torch.no_grad():
                    lpips_150.append(float(lpips_fn(t1, t2).item()))
            meta["cover_psnr_150_mean"] = float(np.mean(psnr_150))
            meta["cover_lpips_150_mean"] = float(np.mean(lpips_150))
            arm_out[f"{cname}_meta"] = meta
            cond_imgs[f"{cname}_150"] = p150_re
            cond_imgs[f"{cname}_151"] = p151_re

        for cname, pils_list in cond_imgs.items():
            if hmode == "dinov2_128":
                dino_model.cuda(); sb_hasher.cuda()
                q_bits = extract_dinov2_128_bits(pils_list)
                dino_model.cpu(); sb_hasher.cpu(); torch.cuda.empty_cache()
                q_embs = None
            else:
                q_embs = sscd.encode_pils(pils_list)
                q_bits = None

            z_plain = invert_batch_plain_ddim(pipe, inv_sched, pils_list, bs=len(pos_pilot))
            inv_tracks = [("plain_ddim50", z_plain)]
            if cname in ("clean", "cross_imprint_150", "sibling_imprint_150") and arm_name in ("adjswap_tail_1024_64", "dct_tail_r24_2048_128", "tripwire_appD_dinov2_128"):
                z_vae, vsec = invert_batch_vae100_ddim(pipe, inv_sched, vae_fp32, pils_list, vae_steps=100, ddim_steps=50, bs=2)
                inv_tracks.append(("vae100_ddim50", z_vae))

            arm_out["conditions"][cname] = {}
            for track_name, z_arr in inv_tracks:
                rows = []
                for k, p_idx in enumerate(pos_pilot):
                    v = verify_sample_blind(
                        z_arr[k], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
                        query_emb=None if q_embs is None else q_embs[k],
                        query_bits=None if q_bits is None else q_bits[k],
                        Q_proj=Q_proj, p_j=p_j_dev if hmode == "dinov2_128" else None,
                        veto_before_ecc=veto_b_ecc, ref_z1_th=5.0, ref_torig_th=2.0,
                        thresholds_primary=th_p, thresholds_sym=th_s,
                    )
                    aud = audit_verification_row(v, true_index=p_idx, true_h_bits=h_true_50[p_idx])
                    rows.append({
                        "uid_pos": p_idx,
                        "exact_idx": aud["exact_idx"],
                        "ecc_exact": aud["ecc_exact"],
                        "Z1": v.get("Z1_all"),
                        "T_orig": v.get("T_orig"),
                        "score_prim": v["score_primary_raw"] if math.isfinite(v["score_primary_raw"]) else None,
                        "v94": v["verdicts_primary"]["t94"],
                        "v90": v["verdicts_primary"]["t90"],
                    })
                cnt94 = {k: sum(r["v94"] == k for r in rows) for k in ("Watermarked", "Forged", "Unverified", "Unwatermarked")}
                cnt90 = {k: sum(r["v90"] == k for r in rows) for k in ("Watermarked", "Forged", "Unverified", "Unwatermarked")}
                arm_out["conditions"][cname][track_name] = {
                    "idx_exact": sum(r["exact_idx"] for r in rows),
                    "ecc_exact": sum(r["ecc_exact"] for r in rows),
                    "verdict_94": cnt94,
                    "verdict_90": cnt90,
                    "rows": rows,
                }
                print(f"  {cname:20s} [{track_name:13s}] | Idx={sum(r['exact_idx'] for r in rows):2d}/{len(pos_pilot)} ECC={sum(r['ecc_exact'] for r in rows):2d}/{len(pos_pilot)} | @94%: {cnt94} | @90%: {cnt90}", flush=True)

        arm_json = out_dir / f"imprint_pilot_{arm_name}.json"
        arm_json.write_text(json.dumps(arm_out, indent=2), encoding="utf-8")
        print(f"Saved {arm_json}", flush=True)

    # --- 3A Optional: BF16 vs TRUE FP32 UNet Precision Parity Check (2 imgs: 1 COCO + 1 SDP) ---
    # Per Codex Round-4: load true FP32 weights directly with TF32 disabled, and compare not only
    # inverted latent cosine & reopened-PNG fidelity, but also exact blind index, ECC, scores, and verdicts!
    if do_fp32_parity:
        print("\n=== [Stage C0 Imprint 3A] BF16 vs TRUE FP32 (TF32 off) Precision Parity (2 imgs: 1 COCO + 1 SDP) ===", flush=True)
        from diffusers import StableDiffusionPipeline
        par_pos = [0, 25]
        adj_p2 = [Image.open(DEV50_DIR / f"arms/adjswap_tail_1024_64/images/{i:03d}.png").convert("RGB") for i in par_pos]
        sib_p2 = [sib_pils_50[i] for i in par_pos]
        zt_2 = torch.from_numpy(invert_batch_plain_ddim(pipe, inv_sched, adj_p2, bs=2)).to(device="cuda", dtype=torch.float32)

        bf_150, bf_151, bf_meta = run_imprint_trajectory(zt_2, sib_p2, use_bf16=True, chunk_bs=2, tag="parity_bf16")
        # Free BF16 UNet & FP16 pipe UNet during true FP32 reference run
        unet_bf16.cpu(); pipe.unet.cpu(); torch.cuda.empty_cache()

        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            pipe_fp32 = StableDiffusionPipeline.from_pretrained(
                str(SD21_PATH), torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False
            )
            true_fp32_unet = pipe_fp32.unet.to("cuda").eval()
            for p in true_fp32_unet.parameters():
                p.requires_grad_(False)
            del pipe_fp32
            fp_150, fp_151, fp_meta = run_imprint_trajectory(zt_2, sib_p2, use_bf16=False, custom_unet=true_fp32_unet, chunk_bs=2, tag="parity_true_fp32")
            del true_fp32_unet
            torch.cuda.empty_cache()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cd
            pipe.unet.cuda()

        pdir = out_dir / "parity_pngs"
        pdir.mkdir(exist_ok=True)
        bf_re, fp_re = [], []
        for k, pid in enumerate(par_pos):
            p_b = pdir / f"bf16_{pid:03d}_s150.png"; bf_150[k].save(p_b)
            p_f = pdir / f"fp32_{pid:03d}_s150.png"; fp_150[k].save(p_f)
            bf_re.append(Image.open(p_b).convert("RGB"))
            fp_re.append(Image.open(p_f).convert("RGB"))

        zinv_bf = invert_batch_plain_ddim(pipe, inv_sched, bf_re, bs=2)
        zinv_fp = invert_batch_plain_ddim(pipe, inv_sched, fp_re, bs=2)
        emb_bf = sscd.encode_pils(bf_re)
        emb_fp = sscd.encode_pils(fp_re)
        ch_adj = make_channel_c0("adjswap_tail_1024_64")
        Q64 = arrs["Q64"]
        h64_sp = arrs["h64_sp"]
        embs_fit = sscd.encode_pils([Image.open(DEV50_DIR / f"arms/adjswap_tail_1024_64/images/{i:03d}.png").convert("RGB") for i in pos_fit_dev])
        sc_a_fit = [score_sscd_sym_and_asym(h64_sp[pos_fit_dev[k]], embs_fit[k], Q64)[1] for k in range(len(pos_fit_dev))]
        th_p_adj = {"t94": calibrate_unconditional_threshold(sc_a_fit, 0.94)["threshold"]}

        cos_bf_fp, psnr_bf_fp, dec_compare = [], [], []
        for k, pid in enumerate(par_pos):
            cos_bf_fp.append(float(np.dot(zinv_bf[k].ravel(), zinv_fp[k].ravel()) / (np.linalg.norm(zinv_bf[k]) * np.linalg.norm(zinv_fp[k]) + 1e-12)))
            mse = float(np.mean((np.asarray(bf_re[k], dtype=np.float32) / 255.0 - np.asarray(fp_re[k], dtype=np.float32) / 255.0) ** 2))
            psnr_bf_fp.append(100.0 if mse < 1e-12 else float(-10.0 * np.log10(mse)))
            vb = verify_sample_blind(zinv_bf[k], gspp, ch_adj, is_dct_carrier=False, hash_mode="sscd", query_emb=emb_bf[k], Q_proj=Q64, veto_before_ecc=True, thresholds_primary=th_p_adj)
            vf = verify_sample_blind(zinv_fp[k], gspp, ch_adj, is_dct_carrier=False, hash_mode="sscd", query_emb=emb_fp[k], Q_proj=Q64, veto_before_ecc=True, thresholds_primary=th_p_adj)
            ab = audit_verification_row(vb, true_index=pid, true_h_bits=h64_sp[pid])
            af = audit_verification_row(vf, true_index=pid, true_h_bits=h64_sp[pid])
            dec_compare.append({
                "uid_pos": pid,
                "bf16": {"exact_idx": ab["exact_idx"], "ecc_exact": ab["ecc_exact"], "Z1": vb.get("Z1_all"), "score_asym": vb["score_primary_raw"], "v94": vb["verdicts_primary"]["t94"]},
                "fp32": {"exact_idx": af["exact_idx"], "ecc_exact": af["ecc_exact"], "Z1": vf.get("Z1_all"), "score_asym": vf["score_primary_raw"], "v94": vf["verdicts_primary"]["t94"]},
            })
        parity_res = {
            "par_pos": par_pos,
            "fp32_true_weights_tf32_off": True,
            "bf16_bs2": bf_meta,
            "true_fp32_bs2": fp_meta,
            "bf16_vs_fp32_inv_latent_cos": cos_bf_fp,
            "bf16_vs_fp32_rgb_psnr": psnr_bf_fp,
            "decision_comparison": dec_compare,
        }
        (out_dir / "parity_bf16_vs_fp32.json").write_text(json.dumps(parity_res, indent=2), encoding="utf-8")
        print(f"  Parity BF16({bf_meta['sec_per_img']:.1f}s/img, loss150={bf_meta['post_update_loss_150_mean']:.4f}) vs TRUE-FP32({fp_meta['sec_per_img']:.1f}s/img, loss150={fp_meta['post_update_loss_150_mean']:.4f}) | inv_cos={cos_bf_fp} rgb_psnr={psnr_bf_fp} | dec={dec_compare}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scrubmag_trace", "dist_asym_audit", "imprint_pilot"])
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[0, 5, 7])
    ap.add_argument("--n-per-stratum", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--do-fp32-parity", action="store_true")
    args = ap.parse_args()
    dev_str = bind_authorized_gpu(args.gpu_slot)
    print(f"[HOST {_HP['host']} GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    if args.cmd == "scrubmag_trace":
        run_scrubmag_trace()
    elif args.cmd == "dist_asym_audit":
        run_dist_asym_audit()
    elif args.cmd == "imprint_pilot":
        arms_list = [a.strip() for a in args.arms.split(",") if a.strip()] or None
        run_imprint_pilot(n_per_stratum=args.n_per_stratum, bs=args.bs, arms_filter=arms_list, do_fp32_parity=args.do_fp32_parity)
