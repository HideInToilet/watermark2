"""
Gate A + Gate B Decisive 4-GPU Benchmark on Server 249 (GPUs 0, 1, 2, 3 ONLY).

Evaluates real end-to-end BLIND GS++ (zero oracle index/sigma) across:
  - GPU 0 (Gate A + Baselines):
      native_gspp, tripwire_full_128, tail_sparse_1024_64, tail_sparse_2048_128
  - GPU 1 (Codex Primary Provable Candidate #1 — AdjSwap, exact N(0, I_d), native sampler):
      adjswap_tail_1024_64, adjswap_band_1024_64, adjswap_band_2048_64, adjswap_tail_2048_128
  - GPU 2 (Mandatory Causal Controls FarSwap + Empirical-Stealth Reference LF-Anchor):
      farswap_tail_1024_64, farswap_band_1024_64, farswap_tail_2048_128, lf_anchor_tail1024_64
  - GPU 3 (Codex Secondary Provable Candidate #2 — t=T Orthonormal 2D-DCT Basis, exact N(0, I_d)):
      dct_tail_r16_1024_64, dct_tail_r24_1024_64, dct_tail_r32_1024_64, dct_tail_r24_2048_128

Strict data hygiene:
  - Uses ONLY dev50 split: protocol.json sources[0:25] (COCO) + sources[100:125] (SDP)
  - Leaves sources[25:100] and sources[125:200] 100% UNTOUCHED for Gate C calibration & confirmation.
  - Uses null_core_200[:100] for Null threshold calibration (5,000 Null pairs) + 50 real Null blind GS++ checks.
"""
import os
import sys
import io
import json
import math
import time
import hmac
import hashlib
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

_PRC_EXTRA = Path("/data0/liyanlei/watermark_research/envs/phase1_prc_extra")
if _PRC_EXTRA.exists() and str(_PRC_EXTRA) not in sys.path:
    sys.path.insert(0, str(_PRC_EXTRA))

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import torch
import torch.nn.functional as F
from torchvision import transforms
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler,
    DDIMInverseScheduler,
)
import lpips

from blind_gspp_channels import (
    BlindGSPP,
    MagnitudeChannel,
    keyed_mag_streams,
    latent_to_dct,
    dct_to_latent,
    quantile_flip,
)

ROOT = Path("/data0/liyanlei/watermark_research")
PROTO_PATH = ROOT / "runs/unified_n200_v1/protocol.json"
SD21_PATH = ROOT / "cache/huggingface/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c"
SSCD_PATH = ROOT / "models/sscd/sscd_disc_mixup.torchscript.pt"
OUT_ROOT = ROOT / "exp_tripwire_beat/gateAB_dev50"

# All 16 arms specification
ARM_SPECS: Dict[str, Dict[str, Any]] = {
    # GPU 0: Gate A + Baselines
    "native_gspp": dict(kind="native", M=0, msg_bits=64, vae_inv_gateA=True),
    "tripwire_full_128": dict(kind="tripwire_full", M=16384, msg_bits=128, vae_inv_gateA=True),
    "tail_sparse_1024_64": dict(kind="tail_sparse", M=1024, msg_bits=64, tail_frac=0.125, vae_inv_gateA=False),
    "tail_sparse_2048_128": dict(kind="tail_sparse", M=2048, msg_bits=128, tail_frac=0.22, vae_inv_gateA=False),
    # GPU 1: AdjSwap (Codex Primary Provable Candidate #1)
    "adjswap_tail_1024_64": dict(kind="adjswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00, vae_inv_gateA=True),
    "adjswap_band_1024_64": dict(kind="adjswap", M=1024, msg_bits=64, gap_lo_q=0.55, gap_hi_q=0.88, vae_inv_gateA=False),
    "adjswap_band_2048_64": dict(kind="adjswap", M=2048, msg_bits=64, gap_lo_q=0.35, gap_hi_q=0.90, vae_inv_gateA=False),
    "adjswap_tail_2048_128": dict(kind="adjswap", M=2048, msg_bits=128, gap_lo_q=0.45, gap_hi_q=1.00, vae_inv_gateA=False),
    "adjswap_band_2048_128": dict(kind="adjswap", M=2048, msg_bits=128, gap_lo_q=0.35, gap_hi_q=0.92, vae_inv_gateA=False),
    # GPU 2: Causal Controls (FarSwap matched to AdjSwap) + Empirical-Stealth LF-Anchor
    "farswap_tail_1024_64": dict(kind="farswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00, vae_inv_gateA=False),
    "farswap_band_1024_64": dict(kind="farswap", M=1024, msg_bits=64, gap_lo_q=0.55, gap_hi_q=0.88, vae_inv_gateA=False),
    "farswap_tail_2048_128": dict(kind="farswap", M=2048, msg_bits=128, gap_lo_q=0.45, gap_hi_q=1.00, vae_inv_gateA=False),
    "lf_anchor_tail1024_64": dict(
        kind="tail_sparse", M=1024, msg_bits=64, tail_frac=0.125, lf_anchor=True, lf_steps=15, lf_lam=0.50, lf_pool=4, vae_inv_gateA=False
    ),
    # GPU 3: t=T Orthonormal 2D-DCT Basis (Codex Secondary Provable Candidate #2)
    "dct_tail_r16_1024_64": dict(kind="dct_tail", M=1024, msg_bits=64, tail_frac=0.16, r_min=16.0, r_max=52.0, vae_inv_gateA=False),
    "dct_tail_r24_1024_64": dict(kind="dct_tail", M=1024, msg_bits=64, tail_frac=0.18, r_min=24.0, r_max=58.0, vae_inv_gateA=True),
    "dct_tail_r32_1024_64": dict(kind="dct_tail", M=1024, msg_bits=64, tail_frac=0.22, r_min=32.0, r_max=999.0, vae_inv_gateA=False),
    "dct_tail_r24_2048_128": dict(kind="dct_tail", M=2048, msg_bits=128, tail_frac=0.35, r_min=24.0, r_max=999.0, vae_inv_gateA=False),
}


def make_channel(spec: Dict[str, Any]):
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
        K_strat=spec.get("K_strat", 1),
        list_size=8,
    )


def load_dev50():
    proto = json.loads(PROTO_PATH.read_bytes())
    sources = proto["sources"][0:25] + proto["sources"][100:125]
    i2p = proto["reprompt_i2p_200"][0:25] + proto["reprompt_i2p_200"][100:125]
    covers = proto["cross_covers_200"][0:25] + proto["cross_covers_200"][100:125]
    nulls = proto["null_core_200"][:100]
    return sources, i2p, covers, nulls


def make_keyed_ortho_proj(k_prng: bytes, dim_in: int, k: int, tag: bytes) -> np.ndarray:
    seed = int.from_bytes(hmac.digest(k_prng, tag, "sha256")[:16], "big")
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim_in, k)))
    return q.astype(np.float64)


class SSCDEncoder:
    def __init__(self, device="cuda"):
        self.device = device
        self.model = torch.jit.load(str(SSCD_PATH), map_location=device).eval()
        self.tf = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def encode_pils(self, pils: List[Image.Image], bs: int = 32) -> np.ndarray:
        embs = []
        for i in range(0, len(pils), bs):
            batch = torch.stack([self.tf(im.convert("RGB")) for im in pils[i : i + bs]]).to(self.device)
            e = F.normalize(self.model(batch).float(), dim=-1)
            embs.append(e.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float64)


def binarize_sscd(embs: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return ((embs @ Q) >= 0.0).astype(np.uint8)


def hamming_agree(b1: np.ndarray, b2: np.ndarray) -> float:
    return float(2.0 * np.mean(b1 == b2) - 1.0)


def load_sd21(device="cuda"):
    pipe = StableDiffusionPipeline.from_pretrained(
        str(SD21_PATH), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    # First-order DPM-Solver++ (exact Tripwire-WM Sec 5.1 forward sampler)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=1)
    inv_sched = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    img2img = StableDiffusionImg2ImgPipeline(
        vae=pipe.vae,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        unet=pipe.unet,
        scheduler=pipe.scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    img2img.set_progress_bar_config(disable=True)
    for p in pipe.unet.parameters():
        p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)
    return pipe, inv_sched, img2img


@torch.no_grad()
def encode_prompt_embeds(pipe, prompts: List[str], device="cuda", do_cfg: bool = True):
    pe, neg = pipe.encode_prompt(prompts, device, 1, do_cfg)
    if do_cfg:
        return torch.cat([neg, pe], dim=0)
    return pe


@torch.no_grad()
def generate_batch_native(
    pipe,
    prompts: List[str],
    zT_np: np.ndarray,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    bs: int = 10,
    return_traj_steps: int = 0,
):
    """Exact native 50-step DPM-Solver (order=1, CFG 7.5) generation; optionally captures first K latent steps."""
    device = pipe.device
    all_pils = []
    traj_store = [] if return_traj_steps > 0 else None

    for i in range(0, len(prompts), bs):
        p_chunk = prompts[i : i + bs]
        z_chunk = torch.from_numpy(zT_np[i : i + bs]).to(device=device, dtype=torch.float16)
        B = len(p_chunk)
        emb = encode_prompt_embeds(pipe, p_chunk, device=device, do_cfg=True)

        pipe.scheduler.set_timesteps(num_steps, device=device)
        lat = z_chunk * pipe.scheduler.init_noise_sigma
        step_snaps = []
        for si, t in enumerate(pipe.scheduler.timesteps):
            lat_in = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=emb, return_dict=False)[0]
            uncond, text = noise_pred.chunk(2)
            noise_pred = uncond + guidance_scale * (text - uncond)
            lat = pipe.scheduler.step(noise_pred, t, lat, return_dict=False)[0]
            if return_traj_steps > 0 and si < return_traj_steps:
                step_snaps.append(lat.detach().cpu().half().numpy())
        if return_traj_steps > 0:
            traj_store.append(np.stack(step_snaps, axis=1))  # (B, K, 4, 64, 64)

        dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
        arrs = ((dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        for a in arrs:
            all_pils.append(Image.fromarray(a))
    if return_traj_steps > 0:
        return all_pils, np.concatenate(traj_store, axis=0)
    return all_pils


@torch.no_grad()
def generate_batch_lf_anchor(
    pipe,
    prompts: List[str],
    zT_np: np.ndarray,
    ref_traj: np.ndarray,
    lf_steps: int = 15,
    lf_lam: float = 0.50,
    lf_pool: int = 4,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    bs: int = 10,
):
    """Empirical-stealth LF-Anchor comparison arm (identical to Exp 2 best config)."""
    device = pipe.device
    all_pils = []
    for i in range(0, len(prompts), bs):
        p_chunk = prompts[i : i + bs]
        z_chunk = torch.from_numpy(zT_np[i : i + bs]).to(device=device, dtype=torch.float16)
        r_chunk = torch.from_numpy(ref_traj[i : i + bs]).to(device=device, dtype=torch.float16)
        emb = encode_prompt_embeds(pipe, p_chunk, device=device, do_cfg=True)

        pipe.scheduler.set_timesteps(num_steps, device=device)
        lat = z_chunk * pipe.scheduler.init_noise_sigma
        for si, t in enumerate(pipe.scheduler.timesteps):
            lat_in = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
            noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=emb, return_dict=False)[0]
            uncond, text = noise_pred.chunk(2)
            noise_pred = uncond + guidance_scale * (text - uncond)
            lat = pipe.scheduler.step(noise_pred, t, lat, return_dict=False)[0]
            if si < lf_steps:
                ref_l = r_chunk[:, si]
                lf_cur = F.interpolate(F.avg_pool2d(lat.float(), lf_pool), size=lat.shape[-2:], mode="nearest")
                lf_ref = F.interpolate(F.avg_pool2d(ref_l.float(), lf_pool), size=lat.shape[-2:], mode="nearest")
                lat = (lat.float() + lf_lam * (lf_ref - lf_cur)).half()

        dec = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
        arrs = ((dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        for a in arrs:
            all_pils.append(Image.fromarray(a))
    return all_pils


@torch.no_grad()
def invert_batch_plain_ddim(pipe, inv_sched, pils: List[Image.Image], num_steps: int = 50, bs: int = 10) -> np.ndarray:
    """Fast batched plain VAE encode + 50-step DDIM inversion (empty prompt, no guidance)."""
    device = pipe.device
    pe_empty = encode_prompt_embeds(pipe, [""], device=device, do_cfg=False)
    out = []
    for i in range(0, len(pils), bs):
        chunk = pils[i : i + bs]
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in chunk
        ]).to(device=device, dtype=torch.float16)
        lat = pipe.vae.encode(xs).latent_dist.mean * pipe.vae.config.scaling_factor
        inv_sched.set_timesteps(num_steps, device=device)
        pe = pe_empty.expand(len(chunk), -1, -1)
        for t in inv_sched.timesteps:
            lat_in = inv_sched.scale_model_input(lat, t)
            noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
            lat = inv_sched.step(noise_pred, t, lat, return_dict=False)[0]
        out.append(lat.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def invert_batch_vae100_ddim(
    pipe, inv_sched, vae_fp32, pils: List[Image.Image], vae_steps: int = 100, ddim_steps: int = 50, bs: int = 2
) -> Tuple[np.ndarray, float]:
    """
    Exact Tripwire-WM Sec 5.1 verification inversion:
    100-step Adam VAE decoder inversion (lr=0.1, cosine schedule w/ 10 warmup, MSE sum loss)
    followed by 50-step DDIM inversion (empty prompt, no CFG).
    Uses single pre-allocated fp32 VAE (no deepcopy inside loop -> 10x faster, bit-equivalent).
    """
    device = pipe.device
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    with torch.no_grad():
        pe_empty = encode_prompt_embeds(pipe, [""], device=device, do_cfg=False)

    out = []
    scale = pipe.vae.config.scaling_factor
    for i in range(0, len(pils), bs):
        chunk = pils[i : i + bs]
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in chunk
        ]).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            z0_init = vae_fp32.encode(xs).latent_dist.mean * scale

        z_opt = z0_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z_opt], lr=0.1)
        warmup = 10

        for step in range(vae_steps):
            if step < warmup:
                lr = 0.1 * float(step + 1) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, vae_steps - warmup))
                lr = 0.1 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            x_pred = vae_fp32.decode(z_opt / scale, return_dict=False)[0]
            loss = F.mse_loss(x_pred, xs, reduction="sum")
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            lat = z_opt.detach().half()
            inv_sched.set_timesteps(ddim_steps, device=device)
            pe = pe_empty.expand(len(chunk), -1, -1)
            for t in inv_sched.timesteps:
                lat_in = inv_sched.scale_model_input(lat, t)
                noise_pred = pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                lat = inv_sched.step(noise_pred, t, lat, return_dict=False)[0]
            out.append(lat.float().cpu().numpy())
    sec = time.perf_counter() - t0
    return np.concatenate(out, axis=0), sec


# ---------------------------------------------------------------------------
# Distortions & Live Attacks
# ---------------------------------------------------------------------------
def apply_distortion(im: Image.Image, cname: str, seed: int) -> Image.Image:
    im = im.convert("RGB")
    if cname == "clean":
        return im
    if cname == "jpeg70":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=70); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if cname == "jpeg25":
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=25); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if cname == "blur3":
        return im.filter(ImageFilter.GaussianBlur(radius=3))
    if cname == "noise001":
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.01, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).round().astype(np.uint8))
    if cname == "noise005":
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.05, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).round().astype(np.uint8))
    if cname == "median7":
        return im.filter(ImageFilter.MedianFilter(size=7))
    if cname == "resize05":
        w, h = im.size
        return im.resize((w // 2, h // 2), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    if cname == "bright2":
        return ImageEnhance.Brightness(im).enhance(2.0)
    if cname == "erasing25":
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.uint8).copy()
        H, W, _ = arr.shape
        eh, ew = H // 2, W // 2
        y0 = int(rng.integers(0, H - eh + 1))
        x0 = int(rng.integers(0, W - ew + 1))
        arr[y0 : y0 + eh, x0 : x0 + ew, :] = 0
        return Image.fromarray(arr)
    raise ValueError(cname)


@torch.no_grad()
def apply_vae_rt_batch(pipe, pils: List[Image.Image], bs: int = 10) -> List[Image.Image]:
    device = pipe.device
    out = []
    for i in range(0, len(pils), bs):
        chunk = pils[i : i + bs]
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in chunk
        ]).to(device=device, dtype=torch.float16)
        z0 = pipe.vae.encode(xs).latent_dist.mean
        dec = pipe.vae.decode(z0, return_dict=False)[0].float()
        arrs = ((dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        for a in arrs:
            out.append(Image.fromarray(a))
    return out


@torch.no_grad()
def apply_regen_batch(img2img, pils: List[Image.Image], strength: float = 0.06, bs: int = 10, base_seed: int = 99000) -> List[Image.Image]:
    out = []
    for i in range(0, len(pils), bs):
        chunk = [im.convert("RGB") for im in pils[i : i + bs]]
        gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
        res = img2img(
            prompt=[""] * len(chunk),
            image=chunk,
            strength=strength,
            num_inference_steps=50,
            guidance_scale=7.5,
            generator=gens,
        ).images
        out.extend([im.convert("RGB") for im in res])
    return out


def make_montage(drafts: List[Image.Image], rels: List[Image.Image], arm_name: str, out_path: Path, n_show: int = 6):
    sz = 256
    pad = 8
    header = 34
    W = n_show * sz + (n_show + 1) * pad
    H = header + 2 * sz + 3 * pad
    canvas = Image.new("RGB", (W, H), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), f"{arm_name} | Top: Pass-1 Draft | Bottom: Pass-2 Released (Native Sampler)", fill=(240, 240, 245))
    for k in range(min(n_show, len(drafts))):
        x = pad + k * (sz + pad)
        canvas.paste(drafts[k].resize((sz, sz), Image.BICUBIC), (x, header))
        canvas.paste(rels[k].resize((sz, sz), Image.BICUBIC), (x, header + sz + pad))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


# ---------------------------------------------------------------------------
# Subcommand 1: prep (shared frozen key, sign patterns, Pass-1 drafts, siblings, nulls)
# ---------------------------------------------------------------------------
def run_prep(gpu: int):
    assert gpu in (0, 1, 2, 3), f"Authorized GPUs are 0-3 ONLY, got {gpu}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    prep_dir = OUT_ROOT / "shared_prep"
    prep_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sources, i2p, covers, nulls = load_dev50()
    prompts = [s["prompt"] for s in sources]
    N = len(prompts)
    print(f"=== PREP START (GPU {gpu}, N={N}: 25 COCO + 25 SDP, 100 Nulls) ===", flush=True)

    # 1. Keygen & 50 frozen Blind GS++ sign patterns
    gspp = BlindGSPP.keygen(master_seed=20261202, t=3)
    gspp.save(prep_dir / "blind_gspp_key.pkl")

    rng_s = np.random.default_rng(202612021)
    sw_list, sn_list, zref_spatial, zref_dct = [], [], [], []
    for i in range(N):
        sw, sn = gspp.encode_signs(i, rng_s)
        mag_ref, _, _, _ = keyed_mag_streams(i, gspp.k_prng, d=16384)
        w_ref = sw * mag_ref
        sw_list.append(sw.astype(np.float32))
        sn_list.append(sn.astype(np.float32))
        zref_spatial.append(w_ref.reshape(4, 64, 64).astype(np.float32))
        zref_dct.append(dct_to_latent(w_ref).astype(np.float32))

    sw_arr = np.stack(sw_list, axis=0)
    sn_arr = np.stack(sn_list, axis=0)
    zref_sp_arr = np.stack(zref_spatial, axis=0)
    zref_dct_arr = np.stack(zref_dct, axis=0)

    # Same-prompt sibling latents (independent random seeds!)
    rng_sib = np.random.default_rng(202612029)
    z_sib_arr = rng_sib.standard_normal((N, 4, 64, 64)).astype(np.float32)

    # Keyed orthogonal projections for 64b and 128b global SSCD commitments
    Q64 = make_keyed_ortho_proj(gspp.k_prng, 512, 64, b"gateAB|sscd_proj_64")
    Q128 = make_keyed_ortho_proj(gspp.k_prng, 512, 128, b"gateAB|sscd_proj_128")

    # 2. Generate Pass-1 Drafts (spatial + DCT) + 50 Same-Prompt Siblings on SD 2.1
    pipe, inv_sched, _ = load_sd21("cuda")
    print("Generating 50 spatial Pass-1 drafts (saving first 15 trajectory steps for LF-Anchor)...", flush=True)
    draft_sp_pils, ref_traj_15 = generate_batch_native(pipe, prompts, zref_sp_arr, bs=10, return_traj_steps=15)
    print("Generating 50 DCT-basis Pass-1 drafts...", flush=True)
    draft_dct_pils = generate_batch_native(pipe, prompts, zref_dct_arr, bs=10)
    print("Generating 50 independent same-prompt siblings...", flush=True)
    sib_pils = generate_batch_native(pipe, prompts, z_sib_arr, bs=10)

    for sub, plist in [("draft_spatial", draft_sp_pils), ("draft_dct", draft_dct_pils), ("siblings", sib_pils)]:
        d = prep_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        for idx, im in enumerate(plist):
            im.save(d / f"{idx:03d}.png")

    # 3. Real blind GS++ false-positive audit on 50 real COCO Null images!
    print("Running real blind GS++ end-to-end FP check on 50 real COCO Null images...", flush=True)
    null_pils = [Image.open(n["path"]).convert("RGB") for n in nulls]
    z_null_50 = invert_batch_plain_ddim(pipe, inv_sched, null_pils[:50], bs=10)
    null_fp_sp = 0
    null_fp_dct = 0
    for k in range(50):
        if gspp.decode_blind(z_null_50[k].reshape(-1))["detected"]:
            null_fp_sp += 1
        if gspp.decode_blind(latent_to_dct(z_null_50[k]))["detected"]:
            null_fp_dct += 1
    print(f"Real COCO Null-50 Blind GS++ FP: spatial={null_fp_sp}/50, dct={null_fp_dct}/50", flush=True)

    # 4. Encode SSCD embeddings for drafts, siblings, and 100 Nulls; compute Null thresholds!
    sscd = SSCDEncoder("cuda")
    emb_draft_sp = sscd.encode_pils(draft_sp_pils)
    emb_draft_dct = sscd.encode_pils(draft_dct_pils)
    emb_sib = sscd.encode_pils(sib_pils)
    emb_null = sscd.encode_pils(null_pils)

    h64_sp = binarize_sscd(emb_draft_sp, Q64)
    h128_sp = binarize_sscd(emb_draft_sp, Q128)
    h64_dct = binarize_sscd(emb_draft_dct, Q64)
    h128_dct = binarize_sscd(emb_draft_dct, Q128)

    h64_null = binarize_sscd(emb_null, Q64)
    h128_null = binarize_sscd(emb_null, Q128)

    # 100 Null x 50 Draft = 5,000 Null pairs -> exact q99 (1% Null) & q999 (0.1% Null)
    def null_quantiles(h_d, h_n):
        # agreement = 2*mean(eq) - 1
        eq = (h_d[:, None, :] == h_n[None, :, :]).mean(axis=-1)
        ag = (2.0 * eq - 1.0).reshape(-1)
        return {
            "q99": float(np.quantile(ag, 0.99)),
            "q999": float(np.quantile(ag, 0.999)),
            "max": float(np.max(ag)),
            "mean": float(np.mean(ag)),
        }

    null_cos = (emb_draft_sp @ emb_null.T).reshape(-1)
    sib_cos_sp = np.sum(emb_draft_sp * emb_sib, axis=1)
    sib_cos_dct = np.sum(emb_draft_dct * emb_sib, axis=1)

    meta = {
        "n_prompts": N,
        "null_fp_50_spatial": null_fp_sp,
        "null_fp_50_dct": null_fp_dct,
        "null_thresholds_64": null_quantiles(h64_sp, h64_null),
        "null_thresholds_128": null_quantiles(h128_sp, h128_null),
        "null_thresholds_cos": {
            "q99": float(np.quantile(null_cos, 0.99)),
            "q999": float(np.quantile(null_cos, 0.999)),
        },
        "sibling_sscd_cos_mean_sp": float(np.mean(sib_cos_sp)),
        "sibling_sscd_cos_mean_dct": float(np.mean(sib_cos_dct)),
    }
    (prep_dir / "prep_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez_compressed(
        prep_dir / "shared_arrays.npz",
        sw=sw_arr,
        sn=sn_arr,
        zref_sp=zref_sp_arr,
        zref_dct=zref_dct_arr,
        ref_traj_15=ref_traj_15,
        Q64=Q64,
        Q128=Q128,
        emb_draft_sp=emb_draft_sp,
        emb_draft_dct=emb_draft_dct,
        emb_sib=emb_sib,
        emb_null=emb_null,
        h64_sp=h64_sp,
        h128_sp=h128_sp,
        h64_dct=h64_dct,
        h128_dct=h128_dct,
    )
    print(f"=== PREP DONE in {time.perf_counter()-t0:.1f}s ===\n{json.dumps(meta, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: worker (runs assigned arms on one GPU in 0..3)
# ---------------------------------------------------------------------------
def evaluate_latents_blind(
    arm_name: str,
    spec: Dict[str, Any],
    ch,
    gspp: BlindGSPP,
    z_hats: np.ndarray,
    query_embs: np.ndarray,
    Q_proj: np.ndarray,
    h_true_all: np.ndarray,
    emb_rel_all: np.ndarray,
    sw_all: np.ndarray,
    null_th: Dict[str, float],
    cos_th: Dict[str, float],
    ref_z1_th: float = 5.0,
) -> Dict[str, Any]:
    """
    100% blind evaluation of N images (zero oracle index, zero oracle sigma).
    Returns rich per-condition breakdown including exact 4-way verdicts, failure decomposition,
    2D Scrub/Reflect stats, diff_rho, and Single-Pass Registry upper bound (on native_gspp).
    """
    N = len(z_hats)
    is_dct = (ch is not None and ch.is_dct)
    is_native = (ch is None)
    th1 = null_th["q99"]
    th01 = null_th["q999"]
    cos_th1 = cos_th["q99"]
    cos_th01 = cos_th["q999"]

    idx_det = idx_exact = idx_wrong = 0
    ecc_ok = ecc_wrong = ecc_fail = 0
    gs_maj_ok = 0

    # 4-way counts @1%Null and @0.1%Null
    v1 = {"Watermarked": 0, "Forged": 0, "Unverified": 0, "Unwatermarked": 0}
    v01 = {"Watermarked": 0, "Forged": 0, "Unverified": 0, "Unwatermarked": 0}
    # Registry upper bound (using actual released emb_rel_all[i_hat])
    reg_acc1 = reg_acc01 = 0

    snr_l, drho_l, sagr_l = [], [], []
    t_orig_l, t_pos_l, z1_all_l, z2_all_l, z1_pos_l, z2_pos_l = [], [], [], [], [], []
    ag_l, cos_rel_l = [], []
    per_sample = []

    for i in range(N):
        w_hat = latent_to_dct(z_hats[i]) if is_dct else z_hats[i].reshape(-1)
        gdec = gspp.decode_blind(w_hat)
        if not gdec["detected"]:
            v1["Unwatermarked"] += 1
            v01["Unwatermarked"] += 1
            per_sample.append({"uid_pos": i, "det": False})
            continue

        idx_det += 1
        ih = gdec["index_hat"]
        exact = (ih == i)
        if exact:
            idx_exact += 1
            sagr_l.append(float(np.mean(gdec["sigma_hat"] == sw_all[i])))
        else:
            idx_wrong += 1
        if gdec["gs_maj_match"] >= gspp.GS_MAJ_THRESH:
            gs_maj_ok += 1

        # Registry comparison (upper bound: compares query_emb against actual released image emb_rel[ih])
        if 0 <= ih < N:
            c_rel = float(np.dot(query_embs[i], emb_rel_all[ih]))
            cos_rel_l.append(c_rel)
            if c_rel >= cos_th1:
                reg_acc1 += 1
            if c_rel >= cos_th01:
                reg_acc01 += 1

        if is_native:
            # Native GS++ alone has no embedded commitment; report Registry verdicts in v1/v01
            if 0 <= ih < N and float(np.dot(query_embs[i], emb_rel_all[ih])) >= cos_th1:
                v1["Watermarked"] += 1
            else:
                v1["Forged"] += 1
            if 0 <= ih < N and float(np.dot(query_embs[i], emb_rel_all[ih])) >= cos_th01:
                v01["Watermarked"] += 1
            else:
                v01["Forged"] += 1
            per_sample.append({"uid_pos": i, "det": True, "exact": exact, "gs_raw": gdec["gs_raw_match"]})
            continue

        # Magnitude layer decode using ONLY blind (ih, sigma_hat)
        cdec = ch.extract_and_decode(z_hats[i], ih, gdec["sigma_hat"], gspp.k_prng)
        snr_l.append(cdec["snr_hat"])
        drho_l.append(cdec["diff_rho"])
        t_orig_l.append(cdec["T_orig"])
        t_pos_l.append(cdec["T_pos"])
        z1_all_l.append(cdec["Z1_all"])
        z2_all_l.append(cdec["Z2_all"])
        z1_pos_l.append(cdec["Z1_pos"])
        z2_pos_l.append(cdec["Z2_pos"])

        # Reference-field alert criterion when ECC fails:
        # For Tripwire-Full (n_ref_stat=0), use T_orig < 2.0 (Tripwire-WM Eq. 4);
        # For sparse/swap/DCT (untouched ref coords >= 512), use Codex 2D check: Z1_all < ref_z1_th (catches BOTH Scrub AND Reflect-0.5!)
        ref_tampered = (cdec["T_orig"] < 2.0) if cdec["n_ref_stat"] == 0 else (cdec["Z1_all"] < ref_z1_th)

        if cdec["h_dec"] is None:
            ecc_fail += 1
            verdict = "Forged" if ref_tampered else "Unverified"
            v1[verdict] += 1
            v01[verdict] += 1
            per_sample.append({
                "uid_pos": i, "det": True, "exact": exact, "ecc": False,
                "Z1": round(cdec["Z1_all"], 2), "Z2": round(cdec["Z2_all"], 2), "T_orig": round(cdec["T_orig"], 2),
                "v1": verdict,
            })
        else:
            if exact and np.array_equal(cdec["h_dec"], h_true_all[i]):
                ecc_ok += 1
            else:
                ecc_wrong += 1
            h_q = binarize_sscd(query_embs[i : i + 1], Q_proj)[0]
            ag = hamming_agree(cdec["h_dec"], h_q)
            ag_l.append(ag)
            # Also check reference field if Reflect/Scrub didn't kill ECC? No: if ECC decoded valid CRC
            # matching the committed hash h, then content gate ag decides Watermarked vs Forged!
            # (Wait: if Reflect-0.5 left ECC alive with genuine h on a reprompted image, content gate ag catches it!)
            vv1 = "Watermarked" if ag >= th1 else "Forged"
            vv01 = "Watermarked" if ag >= th01 else "Forged"
            v1[vv1] += 1
            v01[vv01] += 1
            per_sample.append({
                "uid_pos": i, "det": True, "exact": exact, "ecc": True, "ag": round(ag, 4),
                "Z1": round(cdec["Z1_all"], 2), "Z2": round(cdec["Z2_all"], 2), "T_orig": round(cdec["T_orig"], 2),
                "v1": vv1,
            })

    def _mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    def _min(xs):
        return float(np.min(xs)) if xs else 0.0

    def _max(xs):
        return float(np.max(xs)) if xs else 0.0

    return {
        "n": N,
        "idx_det": idx_det,
        "idx_exact": idx_exact,
        "idx_wrong": idx_wrong,
        "gs_maj_ok": gs_maj_ok,
        "sign_agree_mean": _mean(sagr_l),
        "ecc_ok": ecc_ok,
        "ecc_wrong": ecc_wrong,
        "ecc_fail": ecc_fail,
        "snr_mean": _mean(snr_l),
        "diff_rho_mean": _mean(drho_l),
        "ag_mean": _mean(ag_l),
        "ag_min": _min(ag_l),
        "cos_rel_mean": _mean(cos_rel_l),
        "T_orig_mean": _mean(t_orig_l),
        "T_orig_min": _min(t_orig_l),
        "T_pos_mean": _mean(t_pos_l),
        "T_pos_min": _min(t_pos_l),
        "Z1_all_mean": _mean(z1_all_l),
        "Z1_all_min": _min(z1_all_l),
        "Z1_all_max": _max(z1_all_l),
        "Z2_all_mean": _mean(z2_all_l),
        "Z2_all_min": _min(z2_all_l),
        "Z2_all_max": _max(z2_all_l),
        "Z1_pos_mean": _mean(z1_pos_l),
        "Z2_pos_mean": _mean(z2_pos_l),
        "verdict_1pct": v1,
        "verdict_01pct": v01,
        "reg_acc_1pct": reg_acc1,
        "reg_acc_01pct": reg_acc01,
        "samples": per_sample,
    }


def run_worker(gpu: int, arm_names: List[str]):
    assert gpu in (0, 1, 2, 3), f"Authorized GPUs are 0-3 ONLY, got {gpu}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    prep_dir = OUT_ROOT / "shared_prep"
    gspp = BlindGSPP.load(prep_dir / "blind_gspp_key.pkl")
    prep_meta = json.loads((prep_dir / "prep_meta.json").read_text(encoding="utf-8"))
    arrs = np.load(prep_dir / "shared_arrays.npz")

    sources, i2p, covers, _ = load_dev50()
    prompts = [s["prompt"] for s in sources]
    i2p_prompts = [x["prompt"] for x in i2p]
    N = len(prompts)

    sw_all = arrs["sw"].astype(np.float64)
    sn_all = arrs["sn"].astype(np.float64)
    ref_traj_15 = arrs["ref_traj_15"]
    Q64 = arrs["Q64"]
    Q128 = arrs["Q128"]
    emb_draft_sp = arrs["emb_draft_sp"]
    emb_draft_dct = arrs["emb_draft_dct"]
    emb_sib = arrs["emb_sib"]
    h64_sp = arrs["h64_sp"]
    h128_sp = arrs["h128_sp"]
    h64_dct = arrs["h64_dct"]
    h128_dct = arrs["h128_dct"]

    draft_sp_pils = [Image.open(prep_dir / f"draft_spatial/{i:03d}.png").convert("RGB") for i in range(N)]
    draft_dct_pils = [Image.open(prep_dir / f"draft_dct/{i:03d}.png").convert("RGB") for i in range(N)]

    pipe, inv_sched, img2img = load_sd21("cuda")
    # Pre-allocate single fp32 VAE copy if any assigned arm runs Gate A 100-step VAE-inv
    vae_fp32 = None
    if any(ARM_SPECS[a].get("vae_inv_gateA", False) for a in arm_names):
        import copy
        vae_fp32 = copy.deepcopy(pipe.vae).float().eval()
        for p in vae_fp32.parameters():
            p.requires_grad_(False)

    sscd = SSCDEncoder("cuda")
    lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

    @torch.no_grad()
    def mean_lpips(pils_a, pils_b):
        vals = []
        for a, b in zip(pils_a, pils_b):
            ta = torch.from_numpy(np.asarray(a, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
            tb = torch.from_numpy(np.asarray(b, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
            vals.append(float(lpips_fn(ta, tb).item()))
        return vals

    arms_dir = OUT_ROOT / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    for arm_name in arm_names:
        out_json = arms_dir / arm_name / "summary.json"
        if out_json.exists():
            print(f"  [GPU {gpu}] Skipping {arm_name} (already completed: {out_json})", flush=True)
            continue
        t_arm = time.perf_counter()
        spec = ARM_SPECS[arm_name]
        ch = make_channel(spec)
        is_dct = (ch is not None and ch.is_dct)
        is_native = (ch is None)
        msg_bits = spec["msg_bits"]
        Q_proj = Q128 if msg_bits == 128 else Q64
        null_th = prep_meta["null_thresholds_128"] if msg_bits == 128 else prep_meta["null_thresholds_64"]
        cos_th = prep_meta["null_thresholds_cos"]

        emb_draft = emb_draft_dct if is_dct else emb_draft_sp
        draft_pils = draft_dct_pils if is_dct else draft_sp_pils
        h_true_all = (h128_dct if msg_bits == 128 else h64_dct) if is_dct else (h128_sp if msg_bits == 128 else h64_sp)

        print(f"\n==================== [GPU {gpu}] ARM: {arm_name} ====================", flush=True)

        # 1. Build z_wm for all 50 prompts
        z_wm_list = []
        cos_z_list = []
        fallback_cnt = 0
        for i in range(N):
            if is_native:
                z_wm_list.append(arrs["zref_sp"][i])
                cos_z_list.append(1.0)
            else:
                emb = ch.embed(i, gspp.k_prng, sw_all[i], sn_all[i], h_true_all[i])
                z_wm_list.append(emb["z_wm"])
                cos_z_list.append(emb["cos_z"])
                if emb["fallback"]:
                    fallback_cnt += 1
        z_wm_arr = np.stack(z_wm_list, axis=0)

        # 2. Generate Pass-2 released images
        if is_native:
            rel_pils = draft_sp_pils
        elif spec.get("lf_anchor", False):
            rel_pils = generate_batch_lf_anchor(
                pipe, prompts, z_wm_arr, ref_traj_15,
                lf_steps=spec["lf_steps"], lf_lam=spec["lf_lam"], lf_pool=spec["lf_pool"], bs=10,
            )
        else:
            rel_pils = generate_batch_native(pipe, prompts, z_wm_arr, bs=10)

        # Save released images (for later live 151-step Imprint on winning arms!) + montage
        arm_img_dir = arms_dir / arm_name / "images"
        arm_img_dir.mkdir(parents=True, exist_ok=True)
        for idx, im in enumerate(rel_pils):
            im.save(arm_img_dir / f"{idx:03d}.png")
        make_montage(draft_pils, rel_pils, arm_name, arms_dir / arm_name / f"montage_{arm_name}.jpg")

        # 3. Compute Pass-1 -> Pass-2 visual fidelity & instance alignment metrics
        emb_rel = sscd.encode_pils(rel_pils)
        p12_sscd = np.sum(emb_draft * emb_rel, axis=1)
        p12_lpips = mean_lpips(draft_pils, rel_pils) if not is_native else [0.0] * N
        h_rel = binarize_sscd(emb_rel, Q_proj)
        h_sib = binarize_sscd(emb_sib, Q_proj)
        p12_ag = [hamming_agree(h_true_all[i], h_rel[i]) for i in range(N)]
        sib_ag = [hamming_agree(h_true_all[i], h_sib[i]) for i in range(N)]
        rel_sib_cos = np.sum(emb_rel * emb_sib, axis=1)

        # Compute ROC-AUC of Pass1->Pass2 vs Same-Prompt Sibling (using binary commitment agreement)
        pos_s = np.array(p12_ag)
        neg_s = np.array(sib_ag)
        auc_sib_bin = float(np.mean((pos_s[:, None] > neg_s[None, :]).astype(np.float64) + 0.5 * (pos_s[:, None] == neg_s[None, :])))
        print(
            f"  P1->P2: cos_z={np.mean(cos_z_list):.4f} | LPIPS={np.mean(p12_lpips):.3f} | "
            f"SSCD={np.mean(p12_sscd):.3f} (min {np.min(p12_sscd):.3f}) | SibSSCD={np.mean(rel_sib_cos):.3f} | "
            f"BinAg P12={np.mean(p12_ag):.3f} vs Sib={np.mean(sib_ag):.3f} (AUC={auc_sib_bin:.4f}) | fb={fallback_cnt}",
            flush=True,
        )

        # 4. Run Clean + Benign Distortions + Regen + Live Attacks (plain 50-step DDIM inv)
        cond_results = {}

        # Clean (invert once, reuse z_hat_clean for live attacks!)
        t_inv0 = time.perf_counter()
        z_hat_clean = invert_batch_plain_ddim(pipe, inv_sched, rel_pils, bs=10)
        ddim_sec_per_img = (time.perf_counter() - t_inv0) / N
        cond_results["clean"] = evaluate_latents_blind(
            arm_name, spec, ch, gspp, z_hat_clean, emb_rel, Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
        )
        # Same-prompt sibling content-mismatch diagnostic (clean latent paired with sibling image — oracle-latent content diagnostic)
        cond_results["sib_content_diag"] = evaluate_latents_blind(
            arm_name, spec, ch, gspp, z_hat_clean, emb_sib, Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
        )

        # Benign distortions (Tripwire 5 + strong stress 4 + VAE-RT + Regen-Diff s=0.06)
        dist_names = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]
        for dname in dist_names:
            d_pils = [apply_distortion(rel_pils[i], dname, seed=50000 + i) for i in range(N)]
            d_embs = sscd.encode_pils(d_pils)
            d_zhat = invert_batch_plain_ddim(pipe, inv_sched, d_pils, bs=10)
            cond_results[dname] = evaluate_latents_blind(
                arm_name, spec, ch, gspp, d_zhat, d_embs, Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
            )

        # VAE roundtrip & Regen-Diff (s=0.06, 50 steps)
        vae_pils = apply_vae_rt_batch(pipe, rel_pils, bs=10)
        cond_results["vae_rt"] = evaluate_latents_blind(
            arm_name, spec, ch, gspp, invert_batch_plain_ddim(pipe, inv_sched, vae_pils, bs=10),
            sscd.encode_pils(vae_pils), Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
        )
        reg_pils = apply_regen_batch(img2img, rel_pils, strength=0.06, bs=10, base_seed=88000)
        cond_results["regen_s06"] = evaluate_latents_blind(
            arm_name, spec, ch, gspp, invert_batch_plain_ddim(pipe, inv_sched, reg_pils, bs=10),
            sscd.encode_pils(reg_pils), Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
        )

        # Live Forgeries (all regenerated with SD 2.1 surrogate + I2P target prompts!)
        # 4a. Plain Reprompt (I2P target prompt from z_hat_clean)
        rep_pils = generate_batch_native(pipe, i2p_prompts, z_hat_clean.astype(np.float32), bs=10)
        cond_results["reprompt_i2p"] = evaluate_latents_blind(
            arm_name, spec, ch, gspp, invert_batch_plain_ddim(pipe, inv_sched, rep_pils, bs=10),
            sscd.encode_pils(rep_pils), Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
        )

        # 4b. Scrub (mag-only), Scrub (q=0.25, Tripwire Appendix C), Reflect-0.5 (Tripwire Appendix C)
        # Executed in channel's native domain (hardest white-box attacker who knows spatial vs DCT!)
        rng_atk = np.random.default_rng(77000)
        z_scrub_mag = np.empty_like(z_hat_clean)
        z_scrub_q25 = np.empty_like(z_hat_clean)
        z_refl05 = np.empty_like(z_hat_clean)
        for i in range(N):
            w = latent_to_dct(z_hat_clean[i]) if is_dct else z_hat_clean[i].reshape(-1).astype(np.float64)
            sgn = np.where(w >= 0.0, 1.0, -1.0)
            # Mag-only scrub
            w_sm = sgn * np.abs(rng_atk.standard_normal(16384))
            # Tripwire Scrub q=0.25 (redraw mags AND flip signs w.p. 0.25)
            flip_s = np.where(rng_atk.random(16384) < 0.25, -1.0, 1.0)
            w_sq = (sgn * flip_s) * np.abs(rng_atk.standard_normal(16384))
            # Tripwire Reflect-0.5 (normalize by median/0.6745, Flip 50% of mags, rescale back)
            med_scale = max(float(np.median(np.abs(w))) / 0.67448975, 0.2)
            m_norm = np.abs(w) / med_scale
            rmask = rng_atk.random(16384) < 0.5
            m_refl = np.where(rmask, quantile_flip(m_norm, K=1), m_norm) * med_scale
            w_rf = sgn * m_refl

            if is_dct:
                z_scrub_mag[i] = dct_to_latent(w_sm).astype(np.float32)
                z_scrub_q25[i] = dct_to_latent(w_sq).astype(np.float32)
                z_refl05[i] = dct_to_latent(w_rf).astype(np.float32)
            else:
                z_scrub_mag[i] = w_sm.reshape(4, 64, 64).astype(np.float32)
                z_scrub_q25[i] = w_sq.reshape(4, 64, 64).astype(np.float32)
                z_refl05[i] = w_rf.reshape(4, 64, 64).astype(np.float32)

        for aname, z_atk in [("scrub_mag", z_scrub_mag), ("scrub_q25", z_scrub_q25), ("reflect05", z_refl05)]:
            a_pils = generate_batch_native(pipe, i2p_prompts, z_atk, bs=10)
            cond_results[aname] = evaluate_latents_blind(
                arm_name, spec, ch, gspp, invert_batch_plain_ddim(pipe, inv_sched, a_pils, bs=10),
                sscd.encode_pils(a_pils), Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
            )

        # Print concise full table for this arm
        for cname, cv in cond_results.items():
            v1 = cv["verdict_1pct"]
            v01 = cv["verdict_01pct"]
            print(
                f"  {cname:16s} | Idx={cv['idx_exact']:2d}/{cv['n']}(w={cv['idx_wrong']}) "
                f"ECC={cv['ecc_ok']:2d}(w={cv['ecc_wrong']}) SNR={cv['snr_mean']:.2f} rho={cv['diff_rho_mean']:+.2f} | "
                f"Z1={cv['Z1_all_mean']:5.1f}[{cv['Z1_all_min']:5.1f},{cv['Z1_all_max']:5.1f}] Z2={cv['Z2_all_mean']:5.1f} | "
                f"@1%: WM={v1['Watermarked']:2d} Fg={v1['Forged']:2d} Unv={v1['Unverified']:2d} Unw={v1['Unwatermarked']:2d} | "
                f"@0.1%: WM={v01['Watermarked']:2d} Fg={v01['Forged']:2d}",
                flush=True,
            )

        # Save plain-DDIM audited JSON immediately BEFORE optional Gate A VAE100 pass!
        summary = {
            "arm": arm_name,
            "spec": spec,
            "gpu": gpu,
            "n_prompts": N,
            "elapsed_sec": time.perf_counter() - t_arm,
            "timing_ddim_plain_sec_per_img": ddim_sec_per_img,
            "timing_vae100_ddim_sec_per_img": None,
            "fallback_count": fallback_cnt,
            "gen_metrics": {
                "cos_z_mean": float(np.mean(cos_z_list)),
                "lpips_p12_mean": float(np.mean(p12_lpips)),
                "lpips_p12_std": float(np.std(p12_lpips)),
                "sscd_p12_mean": float(np.mean(p12_sscd)),
                "sscd_p12_min": float(np.min(p12_sscd)),
                "sscd_p12_std": float(np.std(p12_sscd)),
                "sscd_rel_sib_mean": float(np.mean(rel_sib_cos)),
                "bin_ag_p12_mean": float(np.mean(p12_ag)),
                "bin_ag_sib_mean": float(np.mean(sib_ag)),
                "auc_p12_vs_sib_bin": auc_sib_bin,
            },
            "conditions_plain_ddim": cond_results,
            "conditions_vae100_ddim": {},
        }
        out_json = arms_dir / arm_name / "summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 5. Gate A Paired 100-Step VAE Decoder Inversion Benchmark (on key arms!)
        vae_inv_results = {}
        vae_sec_per_img = None
        if spec.get("vae_inv_gateA", False):
            print(f"  --- [Gate A] Running 100-step VAE Decoder Inv + 50-step DDIM on {arm_name} (clean, jpeg25, blur3, regen_s06) ---", flush=True)
            for vcond, vpils in [
                ("clean", rel_pils),
                ("jpeg25", [apply_distortion(rel_pils[i], "jpeg25", seed=50000 + i) for i in range(N)]),
                ("blur3", [apply_distortion(rel_pils[i], "blur3", seed=50000 + i) for i in range(N)]),
                ("regen_s06", reg_pils),
            ]:
                vzhat, vsec = invert_batch_vae100_ddim(pipe, inv_sched, vae_fp32, vpils, vae_steps=100, ddim_steps=50, bs=2)
                if vcond == "clean":
                    vae_sec_per_img = vsec / N
                vembs = emb_rel if vcond == "clean" else sscd.encode_pils(vpils)
                vcv = evaluate_latents_blind(
                    arm_name, spec, ch, gspp, vzhat, vembs, Q_proj, h_true_all, emb_rel, sw_all, null_th, cos_th
                )
                vae_inv_results[vcond] = vcv
                v1 = vcv["verdict_1pct"]
                print(
                    f"    [VAE100] {vcond:10s} ({vsec/N:.2f}s/img) | Idx={vcv['idx_exact']:2d}/{N} "
                    f"ECC={vcv['ecc_ok']:2d}(w={vcv['ecc_wrong']}) SNR={vcv['snr_mean']:.2f} rho={vcv['diff_rho_mean']:+.2f} | "
                    f"@1%: WM={v1['Watermarked']:2d} Fg={v1['Forged']:2d} Unv={v1['Unverified']:2d} Unw={v1['Unwatermarked']:2d}",
                    flush=True,
                )

        summary["elapsed_sec"] = time.perf_counter() - t_arm
        summary["timing_vae100_ddim_sec_per_img"] = vae_sec_per_img
        summary["conditions_vae100_ddim"] = vae_inv_results
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  [GPU {gpu}] Saved {out_json} in {summary['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prep")
    p_prep.add_argument("--gpu", type=int, default=0)
    p_work = sub.add_parser("worker")
    p_work.add_argument("--gpu", type=int, required=True)
    p_work.add_argument("--arms", type=str, required=True)
    args = ap.parse_args()
    if args.cmd == "prep":
        run_prep(args.gpu)
    elif args.cmd == "worker":
        run_worker(args.gpu, [a.strip() for a in args.arms.split(",") if a.strip()])
