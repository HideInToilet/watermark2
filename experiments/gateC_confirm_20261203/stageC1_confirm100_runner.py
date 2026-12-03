"""
Stage C1: Preregistered Gate C Calibration (cal50) + Core Decisive Confirmation (confirm100).
Executes on Server 196 physical GPU 0 ONLY, strictly bound by NVIDIA UUID BEFORE CUDA init.

Zero-leakage architecture:
  - Manifest: gateC_manifest_v1.json (verified 0 overlap across dev50/cal50/confirm100/aux/null)
  - Public frozen projections: public_ortho_projs_v1.npz (SHA-256 asserted before use)
  - Independent OS-CSPRNG keys: aux_fit_key, cal50_key, confirm_block_{0..4} (5 balanced 10 COCO + 10 SDP blocks)
  - ONE unified blind verifier (`gateC_core.verify_sample_blind`) for ALL conditions & arms
  - Per-(arm, block, condition, verifier_track) atomic checkpointing with artifact digests & row-count checks

Subcommands:
  1. fit_tripwire_aux : Fit Tripwire-WM Appendix D bit weights p_j on aux_fit_500 (Algorithm 3)
                        + auxiliary 99.5% native threshold on aux_thresh prompts.
  2. run_cal50        : Run all 8 core arms on cal50, freeze 94%/90% unconditional thresholds
                        (primary S_asym / Eq.3 LLR + paired S_sym ablation + Registry) BEFORE confirm100.
  3. run_confirm_prep : Generate 5 independent confirmation blocks (drafts, siblings, released PNGs,
                        per-image energy ||z'-z||^2, exact Haar-LL leakage, LPIPS/SSCD, registry DB).
  4. run_confirm_eval : Evaluate Clean, published Tripwire-5, Dist9, VAE-RT, Regen06, SD2.1 & SD1.5
                        I2P Reprompt, ScrubMag/ScrubQ25/Reflect05 (+ matched VAE100 track) on confirm100.
  5. run_confirm_imprint : Evaluate live 150-update (primary) & 151-update (sensitivity) Adam Imprint
                        on Same-Prompt Sibling covers & Cross-COCO covers (+ matched VAE100 track).
"""
import os
import sys
import io
import gc
import copy
import json
import math
import time
import hashlib
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

from gateC_core import (
    bind_249_gpu,
    BlindGSPP,
    MagnitudeChannel,
    keyed_mag_streams,
    latent_to_dct,
    dct_to_latent,
    quantile_flip,
    binarize_sscd,
    fit_tripwire_bit_weights,
    score_tripwire_weighted_llr,
    verify_sample_blind,
    audit_verification_row,
    calibrate_unconditional_threshold,
)

# ---------------------------------------------------------------------------
# Frozen Server 249 Asset Paths & Integrity Digests (/data0/liyanlei/watermark_research)
# ---------------------------------------------------------------------------
ROOT_249 = Path("/data0/liyanlei/watermark_research")
GATEC_ROOT = ROOT_249 / "exp_tripwire_beat/gateC_20261203"
PROTO_PATH = ROOT_249 / "runs/unified_n200_v1/protocol.json"
MANIFEST_PATH = GATEC_ROOT / "protocol/gateC_manifest_v1.json"
PROJ_PATH = GATEC_ROOT / "protocol/public_ortho_projs_v1.npz"
COVERS_DIR = ROOT_249 / "datasets/coco_test2017_official/test2017"
SEMBIND_DIR = ROOT_249 / "models/sembind"
SEMBIND_CODE_DIR = ROOT_249 / "third_party/SemBind"
SD21_PATH = ROOT_249 / "cache/huggingface/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c"
SD15_HUB = ROOT_249 / "cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots"
SSCD_PATH = ROOT_249 / "models/sscd/sscd_disc_mixup.torchscript.pt"

OUT_C1 = GATEC_ROOT / "stageC1_confirm100"

# Published Tripwire-WM Sec 5.1 Table 2 five distortions (JPEG70, Blur3, Noise0.01, Median7, Resize0.5)
TRIPWIRE_5 = ["jpeg70", "blur3", "noise001", "median7", "resize05"]
# Historical Gate B Dist9
DIST_9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]

# 8 Core Preregistered Arms (priority ordered)
CORE_ARMS: Dict[str, Dict[str, Any]] = {
    "adjswap_tail_1024_64": dict(
        kind="adjswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00,
        is_dct=False, hash_mode="sscd", veto_before_ecc=True, run_vae100=True,
        role="Primary Headline (Spatial GS++, AdjSwap-64, SSCD+S_asym, unconditional Z1<5)",
    ),
    "dct_tail_r24_2048_128": dict(
        kind="dct_tail", M=2048, msg_bits=128, tail_frac=0.35, r_min=24.0, r_max=999.0,
        is_dct=True, hash_mode="sscd", veto_before_ecc=True, run_vae100=True,
        role="Secondary Robustness Companion (DCT GS++, DCT-Shell-128, SSCD+S_asym, unconditional Z1<5)",
    ),
    "tripwire_appD_dinov2_128": dict(
        kind="tripwire_full", M=16384, msg_bits=128,
        is_dct=False, hash_mode="dinov2_128", veto_before_ecc=False, run_vae100=True,
        role="Tripwire-WM Appendix D variant, GS++, reproduced from paper (DINOv2+SemBind_128, Eq.3 LLR, T_orig<2 on ECC fail)",
    ),
    "tripwire_full_sscd_128": dict(
        kind="tripwire_full", M=16384, msg_bits=128,
        is_dct=False, hash_mode="sscd", veto_before_ecc=False, run_vae100=False,
        role="Common-Hash Full-Reflection Control (Spatial GS++, Full-Reflect-128, SSCD+S_asym, T_orig<2 on ECC fail)",
    ),
    "farswap_tail_1024_64": dict(
        kind="farswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00,
        is_dct=False, hash_mode="sscd", veto_before_ecc=True, run_vae100=False,
        role="Matched-Energy Locality Causal Control (Spatial GS++, FarSwap-64, SSCD+S_asym)",
    ),
    "dct_tail_r24_1024_64": dict(
        kind="dct_tail", M=1024, msg_bits=64, tail_frac=0.18, r_min=24.0, r_max=58.0,
        is_dct=True, hash_mode="sscd", veto_before_ecc=True, run_vae100=False,
        role="Prespecified 64b Carrier/Payload Diagnostic (DCT GS++, DCT-Shell-64, SSCD+S_asym)",
    ),
    "native_gspp_spatial": dict(
        kind="native", M=0, msg_bits=64,
        is_dct=False, hash_mode="none", veto_before_ecc=False, run_vae100=False,
        role="Bare Spatial GS++ Sign Carrier + Single-Pass Registry (keyed by decoded index)",
    ),
    "native_gspp_dct": dict(
        kind="native", M=0, msg_bits=64,
        is_dct=True, hash_mode="none", veto_before_ecc=False, run_vae100=False,
        role="Bare DCT GS++ Sign Carrier Control + Single-Pass Registry (isolates DCT sign carrier gain)",
    ),
}


def make_channel_c1(arm_name: str) -> Optional[MagnitudeChannel]:
    spec = CORE_ARMS[arm_name]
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


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def load_frozen_manifest_and_projs():
    import numpy as np
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    npz = np.load(PROJ_PATH)
    Q64 = np.ascontiguousarray(npz["Q64"], dtype=np.float64)
    Q128 = np.ascontiguousarray(npz["Q128"], dtype=np.float64)
    assert sha256_bytes(Q64.tobytes()) == manifest["public_projections"]["Q64_sha256"], "Q64 digest mismatch!"
    assert sha256_bytes(Q128.tobytes()) == manifest["public_projections"]["Q128_sha256"], "Q128 digest mismatch!"
    return manifest, proto, Q64, Q128


def get_or_create_key(key_name: str) -> BlindGSPP:
    kdir = OUT_C1 / "keys"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / f"{key_name}.pkl"
    if kpath.exists():
        return BlindGSPP.load(kpath, use_fast_gf2=True)
    gspp = BlindGSPP.keygen_fresh(key_id=key_name)
    gspp.save(kpath)
    return gspp


def apply_distortion(im, kind: str, seed: int = 0):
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


class ModelSuite:
    """Manages SD 2.1, SD 1.5 (lazy), SSCD, DINOv2+SemBind_128 (CPU-swapped to keep peak VRAM low), and LPIPS."""

    def __init__(self, load_dinov2: bool = True, load_lpips: bool = False):
        import torch
        import torch.nn.functional as F
        from torchvision import transforms
        from diffusers import (
            StableDiffusionPipeline,
            StableDiffusionImg2ImgPipeline,
            DPMSolverMultistepScheduler,
            DDIMInverseScheduler,
        )

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.pipe = StableDiffusionPipeline.from_pretrained(
            str(SD21_PATH), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, solver_order=1)
        self.inv_sched = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.img2img = StableDiffusionImg2ImgPipeline(
            vae=self.pipe.vae, text_encoder=self.pipe.text_encoder, tokenizer=self.pipe.tokenizer,
            unet=self.pipe.unet, scheduler=self.pipe.scheduler,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        )
        self.img2img.set_progress_bar_config(disable=True)
        for p in self.pipe.unet.parameters():
            p.requires_grad_(False)
        for p in self.pipe.vae.parameters():
            p.requires_grad_(False)
        self.vae_fp32 = copy.deepcopy(self.pipe.vae).float().eval()
        for p in self.vae_fp32.parameters():
            p.requires_grad_(False)
        self.vae_fp32.cpu()

        self.sscd_model = torch.jit.load(str(SSCD_PATH), map_location="cuda").eval()
        self.sscd_tf = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.lpips_fn = None
        if load_lpips:
            import lpips
            self.lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

        self.dino_proc = None
        self.dino_model = None
        self.sb_hasher = None
        if load_dinov2:
            from transformers import AutoImageProcessor, AutoModel
            if str(SEMBIND_CODE_DIR) not in sys.path:
                sys.path.insert(0, str(SEMBIND_CODE_DIR))
            from model import AttnSupConHashingModel
            self.dino_proc = AutoImageProcessor.from_pretrained(str(SEMBIND_DIR / "dinov2-giant"), local_files_only=True)
            self.dino_model = AutoModel.from_pretrained(str(SEMBIND_DIR / "dinov2-giant"), local_files_only=True).cpu().eval()
            self.sb_hasher = AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=1024)
            self.sb_hasher.load_state_dict(
                torch.load(str(SEMBIND_DIR / "sembind_masker.pth"), map_location="cpu", weights_only=True), strict=True
            )
            self.sb_hasher.cpu().eval()

        self.pipe_sd15 = None

    def ensure_sd15(self):
        if self.pipe_sd15 is not None:
            return self.pipe_sd15
        import torch
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        snaps = sorted([p for p in SD15_HUB.iterdir() if p.is_dir()])
        assert snaps, f"No SD 1.5 snapshot found in {SD15_HUB}"
        p15 = StableDiffusionPipeline.from_pretrained(
            str(snaps[0]), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
        ).cpu()
        p15.set_progress_bar_config(disable=True)
        p15.scheduler = DPMSolverMultistepScheduler.from_config(p15.scheduler.config, solver_order=1)
        self.pipe_sd15 = p15
        return self.pipe_sd15

    def encode_prompt_embeds(self, pipe, prompts: List[str], do_cfg: bool = True):
        import torch
        with torch.no_grad():
            pe, neg = pipe.encode_prompt(prompts, "cuda", 1, do_cfg)
            return torch.cat([neg, pe], dim=0) if do_cfg else pe

    def generate_native(self, prompts: List[str], zT_np, bs: int = 10, use_sd15: bool = False):
        import numpy as np
        import torch
        from PIL import Image
        if use_sd15:
            p_run = self.ensure_sd15()
            self.pipe.to("cpu"); torch.cuda.empty_cache()
            p_run.to("cuda")
        else:
            p_run = self.pipe

        all_pils = []
        try:
            with torch.no_grad():
                for i in range(0, len(prompts), bs):
                    p_chunk = prompts[i : i + bs]
                    z_chunk = torch.from_numpy(zT_np[i : i + bs]).to(device="cuda", dtype=torch.float16)
                    emb = self.encode_prompt_embeds(p_run, p_chunk, do_cfg=True)
                    p_run.scheduler.set_timesteps(50, device="cuda")
                    lat = z_chunk * p_run.scheduler.init_noise_sigma
                    for t in p_run.scheduler.timesteps:
                        lat_in = p_run.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                        np_out = p_run.unet(lat_in, t, encoder_hidden_states=emb, return_dict=False)[0]
                        u, txt = np_out.chunk(2)
                        lat = p_run.scheduler.step(u + 7.5 * (txt - u), t, lat, return_dict=False)[0]
                    dec = p_run.vae.decode(lat / p_run.vae.config.scaling_factor, return_dict=False)[0].float()
                    arrs = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                    for a in arrs:
                        all_pils.append(Image.fromarray(a))
        finally:
            if use_sd15:
                p_run.to("cpu"); torch.cuda.empty_cache()
                self.pipe.to("cuda")
        return all_pils

    def invert_plain_ddim(self, pils, bs: int = 10):
        import numpy as np
        import torch
        from PIL import Image
        out = []
        with torch.no_grad():
            pe_empty = self.encode_prompt_embeds(self.pipe, [""], do_cfg=False)
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                xs = torch.stack([
                    torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float16)
                lat = self.pipe.vae.encode(xs).latent_dist.mean * self.pipe.vae.config.scaling_factor
                self.inv_sched.set_timesteps(50, device="cuda")
                pe = pe_empty.expand(len(chunk), -1, -1)
                for t in self.inv_sched.timesteps:
                    lat_in = self.inv_sched.scale_model_input(lat, t)
                    np_out = self.pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                    lat = self.inv_sched.step(np_out, t, lat, return_dict=False)[0]
                out.append(lat.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def invert_vae100_ddim(self, pils, bs: int = 4):
        import numpy as np
        import torch
        from PIL import Image
        t0 = time.perf_counter()
        self.vae_fp32.cuda()
        out = []
        try:
            pe_empty = self.encode_prompt_embeds(self.pipe, [""], do_cfg=False)
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                xs = torch.stack([
                    torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float32)
                with torch.no_grad():
                    z0_init = self.vae_fp32.encode(xs).latent_dist.mean * self.pipe.vae.config.scaling_factor
                z0 = torch.nn.Parameter(z0_init.clone())
                opt = torch.optim.Adam([z0], lr=0.01)
                for _ in range(100):
                    opt.zero_grad()
                    recon = self.vae_fp32.decode(z0 / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
                    ((recon - xs) ** 2).mean().backward()
                    opt.step()
                with torch.no_grad():
                    lat = z0.detach().to(dtype=torch.float16)
                    self.inv_sched.set_timesteps(50, device="cuda")
                    pe = pe_empty.expand(len(chunk), -1, -1)
                    for t in self.inv_sched.timesteps:
                        lat_in = self.inv_sched.scale_model_input(lat, t)
                        np_out = self.pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                        lat = self.inv_sched.step(np_out, t, lat, return_dict=False)[0]
                    out.append(lat.float().cpu().numpy())
        finally:
            self.vae_fp32.cpu(); torch.cuda.empty_cache()
        return np.concatenate(out, axis=0), time.perf_counter() - t0

    def encode_sscd(self, pils, bs: int = 32):
        import numpy as np
        import torch
        import torch.nn.functional as F
        embs = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                batch = torch.stack([self.sscd_tf(im.convert("RGB")) for im in pils[i : i + bs]]).to("cuda")
                e = F.normalize(self.sscd_model(batch).float(), dim=-1)
                embs.append(e.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float64)

    def encode_dinov2_128(self, pils, bs: int = 16):
        import numpy as np
        import torch
        import torch.nn.functional as F
        self.dino_model.cuda(); self.sb_hasher.cuda()
        outs = []
        try:
            with torch.no_grad():
                for i in range(0, len(pils), bs):
                    inp = self.dino_proc(images=[im.convert("RGB") for im in pils[i : i + bs]], return_tensors="pt").to("cuda")
                    cls = self.dino_model(**inp).last_hidden_state[:, 0, :]
                    cls = F.normalize(cls, dim=1)
                    feat = self.sb_hasher.proj_head(self.sb_hasher.encoder(cls))
                    logits = self.sb_hasher.hash_head(feat)
                    outs.append((logits[:, :128] > 0.0).to(torch.uint8).cpu().numpy())
        finally:
            self.dino_model.cpu(); self.sb_hasher.cpu(); torch.cuda.empty_cache()
        return np.concatenate(outs, axis=0)

    def vae_roundtrip(self, pils, bs: int = 10):
        import numpy as np
        import torch
        from PIL import Image
        out = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                xs = torch.stack([
                    torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float16)
                dec = self.pipe.vae.decode(self.pipe.vae.encode(xs).latent_dist.mean, return_dict=False)[0].float()
                arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for a in arr:
                    out.append(Image.fromarray(a))
        return out

    def regen_s06(self, pils, base_seed: int, bs: int = 10):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
                out.extend(self.img2img(
                    prompt=[""] * len(chunk), image=chunk, strength=0.06,
                    num_inference_steps=50, guidance_scale=1.0, generator=gens,
                ).images)
        return out

    def lpips_pair(self, pils_a, pils_b) -> List[float]:
        import numpy as np
        import torch
        vals = []
        with torch.no_grad():
            for a, b in zip(pils_a, pils_b):
                t1 = torch.from_numpy(np.asarray(a, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
                t2 = torch.from_numpy(np.asarray(b, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
                vals.append(float(self.lpips_fn(t1, t2).item()))
        return vals


# ---------------------------------------------------------------------------
# Subcommand 1: Fit Tripwire-WM Appendix D Bit Weights p_j on Disjoint aux_fit_500
# ---------------------------------------------------------------------------
def cmd_fit_tripwire_aux(n_fit: int = 500, n_thresh: int = 200):
    import numpy as np
    manifest, _, _, _ = load_frozen_manifest_and_projs()
    out_dir = OUT_C1 / "tripwire_aux_fit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "tripwire_appD_aux_fit.json"
    if out_json.exists():
        print(f"Already exists: {out_json}", flush=True)
        return

    t0 = time.perf_counter()
    ms = ModelSuite(load_dinov2=True, load_lpips=False)
    gspp = get_or_create_key("aux_fit_key")
    ch = make_channel_c1("tripwire_appD_dinov2_128")
    rng = np.random.default_rng(2026120301)

    # 1. Fit p_j on n_fit disjoint COCO captions (Algorithm 3)
    fit_prompts = [x["prompt"] for x in manifest["aux_fit_500"][:n_fit]]
    print(f"=== [C1 Aux Fit] Generating {n_fit} draft+release pairs for Tripwire-WM Appendix D p_j ===", flush=True)
    h_draft_all, h_rel_all = [], []
    for start in range(0, n_fit, 25):
        end = min(n_fit, start + 25)
        B = end - start
        p_chunk = fit_prompts[start:end]
        sw_l, sn_l, zref_l = [], [], []
        for k in range(B):
            idx = start + k
            sw, sn, _ = gspp.encode_signs(idx, rng)
            mag_ref, _, _, _ = keyed_mag_streams(idx, gspp.k_prng, d=16384)
            sw_l.append(sw); sn_l.append(sn)
            zref_l.append((sw * mag_ref).reshape(4, 64, 64).astype(np.float32))
        draft_pils = ms.generate_native(p_chunk, np.stack(zref_l, axis=0), bs=10)
        hd = ms.encode_dinov2_128(draft_pils)
        zwm_l = [ch.embed(start + k, gspp.k_prng, sw_l[k], sn_l[k], hd[k])["z_wm"] for k in range(B)]
        rel_pils = ms.generate_native(p_chunk, np.stack(zwm_l, axis=0), bs=10)
        hr = ms.encode_dinov2_128(rel_pils)
        h_draft_all.append(hd); h_rel_all.append(hr)
        print(f"  fit progress: {end}/{n_fit} ({time.perf_counter()-t0:.1f}s)", flush=True)

    h_draft_all = np.concatenate(h_draft_all, axis=0)
    h_rel_all = np.concatenate(h_rel_all, axis=0)
    p_j = fit_tripwire_bit_weights(h_draft_all, h_rel_all)

    # 2. Separate auxiliary threshold cohort (strictly disjoint indices offset +10000!)
    th_prompts = [x["prompt"] for x in manifest["aux_thresh_1000"][:n_thresh]]
    print(f"=== [C1 Aux Thresh] Evaluating {n_thresh} disjoint COCO pairs for native 99.5% / 98% Tripwire check ===", flush=True)
    th_scores = []
    for start in range(0, n_thresh, 25):
        end = min(n_thresh, start + 25)
        B = end - start
        p_chunk = th_prompts[start:end]
        sw_l, sn_l, zref_l = [], [], []
        for k in range(B):
            idx = 10000 + start + k
            sw, sn, _ = gspp.encode_signs(idx, rng)
            mag_ref, _, _, _ = keyed_mag_streams(idx, gspp.k_prng, d=16384)
            sw_l.append(sw); sn_l.append(sn)
            zref_l.append((sw * mag_ref).reshape(4, 64, 64).astype(np.float32))
        draft_pils = ms.generate_native(p_chunk, np.stack(zref_l, axis=0), bs=10)
        hd = ms.encode_dinov2_128(draft_pils)
        zwm_l = [ch.embed(10000 + start + k, gspp.k_prng, sw_l[k], sn_l[k], hd[k])["z_wm"] for k in range(B)]
        rel_pils = ms.generate_native(p_chunk, np.stack(zwm_l, axis=0), bs=10)
        hr = ms.encode_dinov2_128(rel_pils)
        for k in range(B):
            _, llr_s, ok = score_tripwire_weighted_llr(hd[k], hr[k], p_j)
            th_scores.append(llr_s if ok else float("-inf"))

    th_arr = np.asarray(th_scores, dtype=np.float64)
    res = {
        "n_fit": n_fit,
        "n_thresh": n_thresh,
        "elapsed_sec": time.perf_counter() - t0,
        "p_j": [float(x) for x in p_j],
        "p_j_mean": float(np.mean(p_j)),
        "p_j_min": float(np.min(p_j)),
        "p_j_max": float(np.max(p_j)),
        "aux_native_q005_995tpr": float(np.quantile(th_arr, 0.005)),
        "aux_native_q02_98tpr": float(np.quantile(th_arr, 0.02)),
        "aux_native_q06_94tpr": float(np.quantile(th_arr, 0.06)),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_json} | p_j mean={res['p_j_mean']:.4f} | aux q005={res['aux_native_q005_995tpr']:.2f}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Calibrate & Freeze Thresholds on cal50 (BEFORE opening confirm100!)
# ---------------------------------------------------------------------------
def cmd_run_cal50():
    import numpy as np
    from PIL import Image
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    cal_dir = OUT_C1 / "cal50"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_idxs = manifest["splits"]["cal50_indices"]
    sources = [proto["sources"][i] for i in cal_idxs]
    prompts = [s["prompt"] for s in sources]
    N = len(sources)
    assert N == 50

    ms = ModelSuite(load_dinov2=True, load_lpips=True)
    gspp = get_or_create_key("cal50_key")

    # Shared cal50 Pass-1 drafts (spatial & DCT) + signs
    prep_npz = cal_dir / "cal50_prep.npz"
    if not prep_npz.exists():
        rng = np.random.default_rng(2026120302)
        sw_arr = np.zeros((N, 16384), dtype=np.float64)
        sn_arr = np.zeros((N, 16384), dtype=np.float64)
        pay_arr = np.zeros((N, gspp.k_total), dtype=np.uint8)
        zref_sp = np.zeros((N, 4, 64, 64), dtype=np.float32)
        zref_dct = np.zeros((N, 4, 64, 64), dtype=np.float32)
        for i in range(N):
            sw, sn, pay = gspp.encode_signs(i, rng)
            mag_ref, _, _, _ = keyed_mag_streams(i, gspp.k_prng, d=16384)
            sw_arr[i] = sw; sn_arr[i] = sn; pay_arr[i] = pay
            w_ref = sw * mag_ref
            zref_sp[i] = w_ref.reshape(4, 64, 64).astype(np.float32)
            zref_dct[i] = dct_to_latent(w_ref).astype(np.float32)
        d_sp = ms.generate_native(prompts, zref_sp, bs=10)
        d_dct = ms.generate_native(prompts, zref_dct, bs=10)
        (cal_dir / "draft_sp").mkdir(exist_ok=True)
        (cal_dir / "draft_dct").mkdir(exist_ok=True)
        for i in range(N):
            d_sp[i].save(cal_dir / f"draft_sp/{i:03d}.png")
            d_dct[i].save(cal_dir / f"draft_dct/{i:03d}.png")
        emb_dsp = ms.encode_sscd(d_sp)
        emb_ddct = ms.encode_sscd(d_dct)
        h_dino_dsp = ms.encode_dinov2_128(d_sp)
        np.savez_compressed(
            prep_npz, sw=sw_arr, sn=sn_arr, pay=pay_arr,
            zref_sp=zref_sp, zref_dct=zref_dct,
            emb_dsp=emb_dsp, emb_ddct=emb_ddct, h_dino_dsp=h_dino_dsp,
        )
    prep = np.load(prep_npz)
    sw_arr, sn_arr, pay_arr = prep["sw"], prep["sn"], prep["pay"]
    h64_sp = binarize_sscd(prep["emb_dsp"], Q64)
    h128_sp = binarize_sscd(prep["emb_dsp"], Q128)
    h64_dct = binarize_sscd(prep["emb_ddct"], Q64)
    h128_dct = binarize_sscd(prep["emb_ddct"], Q128)
    h_dino_sp = prep["h_dino_dsp"]

    frozen_ths = {
        "split": "cal50",
        "n_cal": N,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "aux_fit_sha256": sha256_file(OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json"),
        "Q64_sha256": manifest["public_projections"]["Q64_sha256"],
        "Q128_sha256": manifest["public_projections"]["Q128_sha256"],
        "arms": {},
    }

    for arm_name, spec in CORE_ARMS.items():
        print(f"\n=== [C1 cal50] {arm_name} ===", flush=True)
        ch = make_channel_c1(arm_name)
        is_dct = spec["is_dct"]
        hmode = spec["hash_mode"]
        Q_proj = None if hmode != "sscd" else (Q128 if spec["msg_bits"] == 128 else Q64)
        if hmode == "dinov2_128":
            h_true = h_dino_sp
        elif hmode == "sscd":
            h_true = (h128_dct if spec["msg_bits"] == 128 else h64_dct) if is_dct else (
                h128_sp if spec["msg_bits"] == 128 else h64_sp
            )
        else:
            h_true = None

        arm_img_dir = cal_dir / "arms" / arm_name / "images"
        arm_img_dir.mkdir(parents=True, exist_ok=True)
        slot_sigs = []
        if ch is None:
            z_wm_arr = prep["zref_dct"] if is_dct else prep["zref_sp"]
            slot_sigs = [None] * N
        else:
            z_wm_list = []
            for i in range(N):
                e = ch.embed(i, gspp.k_prng, sw_arr[i], sn_arr[i], h_true[i])
                z_wm_list.append(e["z_wm"])
                slot_sigs.append(e["slot_sig"])
            z_wm_arr = np.stack(z_wm_list, axis=0)

        if all((arm_img_dir / f"{i:03d}.png").exists() for i in range(N)):
            rel_pils = [Image.open(arm_img_dir / f"{i:03d}.png").convert("RGB") for i in range(N)]
        else:
            rel_pils = ms.generate_native(prompts, z_wm_arr, bs=10)
            for i, im in enumerate(rel_pils):
                im.save(arm_img_dir / f"{i:03d}.png")
            rel_pils = [Image.open(arm_img_dir / f"{i:03d}.png").convert("RGB") for i in range(N)]

        q_embs = ms.encode_sscd(rel_pils)
        q_bits = ms.encode_dinov2_128(rel_pils) if hmode == "dinov2_128" else None
        reg_db = {i: q_embs[i] for i in range(N)}

        # Plain DDIM50 + optional VAE100+DDIM50 on cal50 Clean
        tracks = {"plain_ddim50": ms.invert_plain_ddim(rel_pils, bs=10)}
        if spec["run_vae100"]:
            z_v, vsec = ms.invert_vae100_ddim(rel_pils, bs=4)
            tracks["vae100_ddim50"] = z_v

        arm_cal = {}
        for tname, z_arr in tracks.items():
            prim_eff, sym_eff, reg_eff = [], [], []
            z1_vals = []
            veto_cnt = 0
            for i in range(N):
                v = verify_sample_blind(
                    z_arr[i], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
                    query_emb=q_embs[i], query_bits=None if q_bits is None else q_bits[i],
                    Q_proj=Q_proj, p_j=p_j_appD if hmode == "dinov2_128" else None,
                    registry_embs=reg_db, veto_before_ecc=spec["veto_before_ecc"],
                    ref_z1_th=5.0, ref_torig_th=2.0,
                )
                prim_eff.append(v["score_primary_eff"])
                sym_eff.append(v["score_sym_eff"])
                reg_eff.append(v["registry_score"] if v["sign_detected"] else float("-inf"))
                if v.get("Z1_all") is not None:
                    z1_vals.append(v["Z1_all"])
                if v["veto_triggered"]:
                    veto_cnt += 1

            c94_p = calibrate_unconditional_threshold(prim_eff, 0.94)
            c90_p = calibrate_unconditional_threshold(prim_eff, 0.90)
            c94_s = calibrate_unconditional_threshold(sym_eff, 0.94)
            c90_s = calibrate_unconditional_threshold(sym_eff, 0.90)
            # Single-Pass Registry has cos=1.0 on identical Clean images; calibrate non-degenerate
            # unrelated-pair cutoffs (q99, q999) strictly on cal50 50x49 off-diagonal released pairs!
            cos_mat = q_embs @ q_embs.T
            off_diag = cos_mat[~np.eye(N, dtype=bool)]
            reg_q99 = float(np.quantile(off_diag, 0.99))
            reg_q999 = float(np.quantile(off_diag, 0.999))
            c94_r = {"feasible": True, "threshold": reg_q99, "basis": "cal50_offdiag_q99", "realized_clean_accepts": int(np.sum(np.asarray(reg_eff) >= reg_q99))}
            c90_r = {"feasible": True, "threshold": reg_q999, "basis": "cal50_offdiag_q999", "realized_clean_accepts": int(np.sum(np.asarray(reg_eff) >= reg_q999))}
            arm_cal[tname] = {
                "primary_94": c94_p, "primary_90": c90_p,
                "sym_94": c94_s, "sym_90": c90_s,
                "registry_q99": c94_r, "registry_q999": c90_r,
                "clean_Z1_min": float(min(z1_vals)) if z1_vals else None,
                "clean_veto_Z1_lt_5": veto_cnt,
            }
            if hmode == "dinov2_128":
                arm_cal[tname]["native_aux_995_th"] = aux_fit["aux_native_q005_995tpr"]
            print(
                f"  [{tname:13s}] Primary 94%={c94_p['threshold']} (realized {c94_p['realized_accepts']}/50) | "
                f"90%={c90_p['threshold']} ({c90_p['realized_accepts']}/50) | "
                f"SYM 94%={c94_s['threshold']} | Z1_min={arm_cal[tname]['clean_Z1_min']} veto={veto_cnt}",
                flush=True,
            )

        # Also measure Z1 < 5.0 veto calibration cost on cal50 Tripwire-5 distortions (NO threshold tuning!)
        if ch is not None and spec["veto_before_ecc"]:
            z1_dist_min = {}
            veto_dist = {}
            for dname in TRIPWIRE_5:
                dpils = [apply_distortion(rel_pils[i], dname, seed=61000 + i) for i in range(N)]
                dz = ms.invert_plain_ddim(dpils, bs=10)
                de = ms.encode_sscd(dpils)
                z1d, vd = [], 0
                for i in range(N):
                    v = verify_sample_blind(
                        dz[i], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
                        query_emb=de[i], Q_proj=Q_proj, veto_before_ecc=True, ref_z1_th=5.0,
                    )
                    if v.get("Z1_all") is not None:
                        z1d.append(v["Z1_all"])
                    if v["veto_triggered"]:
                        vd += 1
                z1_dist_min[dname] = float(min(z1d)) if z1d else None
                veto_dist[dname] = vd
            arm_cal["cal50_tw5_veto_cost"] = {"Z1_min_by_dist": z1_dist_min, "veto_count_by_dist": veto_dist}
            print(f"  [cal50 TW5 veto audit] Z1_min={z1_dist_min} | veto={veto_dist}", flush=True)

        frozen_ths["arms"][arm_name] = arm_cal

    out_th = OUT_C1 / "cal50_frozen_thresholds.json"
    out_th.write_text(json.dumps(frozen_ths, indent=2), encoding="utf-8")
    print(f"\nFROZEN {out_th} (sha256={sha256_file(out_th)[:16]})", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Generate 5 Independent Confirmation Key Blocks (confirm100)
# ---------------------------------------------------------------------------
def cmd_run_confirm_prep(arms: List[str]):
    import numpy as np
    from PIL import Image
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    th_path = OUT_C1 / "cal50_frozen_thresholds.json"
    assert th_path.exists(), "MUST freeze cal50_frozen_thresholds.json BEFORE opening confirm100!"

    ms = ModelSuite(load_dinov2=True, load_lpips=True)
    cnf_dir = OUT_C1 / "confirm100"
    cnf_dir.mkdir(parents=True, exist_ok=True)

    for blk in manifest["splits"]["confirm100_blocks"]:
        bid = blk["block_id"]
        idxs = blk["indices"]
        B = len(idxs)
        assert B == 20
        sources = [proto["sources"][i] for i in idxs]
        prompts = [s["prompt"] for s in sources]
        gspp = get_or_create_key(f"confirm_block_{bid}")

        bdir = cnf_dir / f"block_{bid}"
        bdir.mkdir(parents=True, exist_ok=True)
        prep_npz = bdir / "block_prep.npz"
        if not prep_npz.exists():
            print(f"\n=== [C1 confirm_prep] Block {bid} shared drafts & siblings (N={B}, fresh key) ===", flush=True)
            rng = np.random.default_rng(2026120310 + bid)
            sw_arr = np.zeros((B, 16384), dtype=np.float64)
            sn_arr = np.zeros((B, 16384), dtype=np.float64)
            pay_arr = np.zeros((B, gspp.k_total), dtype=np.uint8)
            zref_sp = np.zeros((B, 4, 64, 64), dtype=np.float32)
            zref_dct = np.zeros((B, 4, 64, 64), dtype=np.float32)
            z_sib = rng.standard_normal((B, 4, 64, 64)).astype(np.float32)
            for k in range(B):
                sw, sn, pay = gspp.encode_signs(k, rng)
                mag_ref, _, _, _ = keyed_mag_streams(k, gspp.k_prng, d=16384)
                sw_arr[k] = sw; sn_arr[k] = sn; pay_arr[k] = pay
                w_ref = sw * mag_ref
                zref_sp[k] = w_ref.reshape(4, 64, 64).astype(np.float32)
                zref_dct[k] = dct_to_latent(w_ref).astype(np.float32)

            d_sp = ms.generate_native(prompts, zref_sp, bs=10)
            d_dct = ms.generate_native(prompts, zref_dct, bs=10)
            sibs = ms.generate_native(prompts, z_sib, bs=10)
            for sub in ("draft_sp", "draft_dct", "siblings"):
                (bdir / sub).mkdir(exist_ok=True)
            for k in range(B):
                d_sp[k].save(bdir / f"draft_sp/{k:02d}.png")
                d_dct[k].save(bdir / f"draft_dct/{k:02d}.png")
                sibs[k].save(bdir / f"siblings/{k:02d}.png")
            emb_dsp = ms.encode_sscd(d_sp)
            emb_ddct = ms.encode_sscd(d_dct)
            emb_sib = ms.encode_sscd(sibs)
            h_dino_dsp = ms.encode_dinov2_128(d_sp)
            h_dino_sib = ms.encode_dinov2_128(sibs)
            np.savez_compressed(
                prep_npz, sw=sw_arr, sn=sn_arr, pay=pay_arr,
                zref_sp=zref_sp, zref_dct=zref_dct, z_sib=z_sib,
                emb_dsp=emb_dsp, emb_ddct=emb_ddct, emb_sib=emb_sib,
                h_dino_dsp=h_dino_dsp, h_dino_sib=h_dino_sib,
            )

        prep = np.load(prep_npz)
        sw_arr, sn_arr = prep["sw"], prep["sn"]
        h64_sp = binarize_sscd(prep["emb_dsp"], Q64)
        h128_sp = binarize_sscd(prep["emb_dsp"], Q128)
        h64_dct = binarize_sscd(prep["emb_ddct"], Q64)
        h128_dct = binarize_sscd(prep["emb_ddct"], Q128)
        h_dino_sp = prep["h_dino_dsp"]
        d_sp_pils = [Image.open(bdir / f"draft_sp/{k:02d}.png").convert("RGB") for k in range(B)]
        d_dct_pils = [Image.open(bdir / f"draft_dct/{k:02d}.png").convert("RGB") for k in range(B)]

        for arm_name in arms:
            spec = CORE_ARMS[arm_name]
            adir = bdir / "arms" / arm_name
            meta_p = adir / "prep_meta.json"
            if meta_p.exists() and (adir / "rel_features.npz").exists():
                continue
            print(f"  [Block {bid}] Preparing {arm_name}...", flush=True)
            (adir / "images").mkdir(parents=True, exist_ok=True)
            ch = make_channel_c1(arm_name)
            is_dct = spec["is_dct"]
            hmode = spec["hash_mode"]
            if hmode == "dinov2_128":
                h_true = h_dino_sp
            elif hmode == "sscd":
                h_true = (h128_dct if spec["msg_bits"] == 128 else h64_dct) if is_dct else (
                    h128_sp if spec["msg_bits"] == 128 else h64_sp
                )
            else:
                h_true = np.zeros((B, 64), dtype=np.uint8)

            embed_rows = []
            z_wm_list = []
            if ch is None:
                z_wm_arr = prep["zref_dct"] if is_dct else prep["zref_sp"]
                for k in range(B):
                    embed_rows.append({"pos": k, "source_uid": sources[k]["uid"], "dataset": sources[k]["dataset"], "cos_z": 1.0, "energy_l2_sq": 0.0, "ll_leak_l2_sq": 0.0, "ll_leak_frac": 0.0, "fallback": False, "slot_sig": None})
            else:
                for k in range(B):
                    e = ch.embed(k, gspp.k_prng, sw_arr[k], sn_arr[k], h_true[k])
                    z_wm_list.append(e["z_wm"])
                    embed_rows.append({
                        "pos": k, "source_uid": sources[k]["uid"], "dataset": sources[k]["dataset"],
                        "cos_z": e["cos_z"], "energy_l2_sq": e["energy_l2_sq"], "norm_ref_sq": e["norm_ref_sq"],
                        "ll_leak_l2_sq": e["ll_leak_l2_sq"], "ll_leak_frac": e["ll_leak_frac"],
                        "n_swapped": e["n_swapped"], "n_prc_sign_mismatch_pairs": e["n_prc_sign_mismatch_pairs"],
                        "fallback": e["fallback"], "slot_sig": e["slot_sig"],
                    })
                z_wm_arr = np.stack(z_wm_list, axis=0)

            rel_pils = ms.generate_native(prompts, z_wm_arr, bs=10)
            png_digests = []
            for k, im in enumerate(rel_pils):
                p = adir / f"images/{k:02d}.png"
                im.save(p)
                png_digests.append(sha256_file(p))
            rel_pils = [Image.open(adir / f"images/{k:02d}.png").convert("RGB") for k in range(B)]
            emb_rel = ms.encode_sscd(rel_pils)
            h_dino_rel = ms.encode_dinov2_128(rel_pils) if hmode == "dinov2_128" else np.zeros((B, 128), dtype=np.uint8)
            draft_pils = d_dct_pils if is_dct else d_sp_pils
            emb_draft = prep["emb_ddct"] if is_dct else prep["emb_dsp"]
            lpips_p12 = ms.lpips_pair(draft_pils, rel_pils)
            sscd_p12 = [float(np.dot(emb_draft[k], emb_rel[k])) for k in range(B)]
            for k in range(B):
                embed_rows[k]["png_sha256"] = png_digests[k]
                embed_rows[k]["lpips_p12"] = lpips_p12[k]
                embed_rows[k]["sscd_p12"] = sscd_p12[k]

            np.savez_compressed(adir / "rel_features.npz", emb_rel=emb_rel, h_true=h_true, h_dino_rel=h_dino_rel)
            meta_p.write_text(json.dumps({
                "arm": arm_name, "block_id": bid, "n": B,
                "cos_z_mean": float(np.mean([r["cos_z"] for r in embed_rows])),
                "energy_l2_sq_mean": float(np.mean([r["energy_l2_sq"] for r in embed_rows])),
                "ll_leak_frac_mean": float(np.mean([r["ll_leak_frac"] for r in embed_rows])),
                "lpips_p12_mean": float(np.mean(lpips_p12)),
                "sscd_p12_mean": float(np.mean(sscd_p12)),
                "fallback_count": sum(r["fallback"] for r in embed_rows),
                "rows": embed_rows,
            }, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helper: Evaluate One Condition on One Block through ONE Unified Verifier
# ---------------------------------------------------------------------------
def eval_block_condition(
    arm_name: str,
    bid: int,
    cond_name: str,
    track_name: str,
    z_arr,
    q_embs,
    q_bits,
    gspp: BlindGSPP,
    ch: Optional[MagnitudeChannel],
    Q_proj,
    p_j_appD,
    reg_db: Dict[int, Any],
    th_p: Dict[str, float],
    th_s: Dict[str, float],
    th_r: Dict[str, float],
    prep,
    rel_feats,
    meta_rows,
) -> Dict[str, Any]:
    spec = CORE_ARMS[arm_name]
    is_dct = spec["is_dct"]
    hmode = spec["hash_mode"]
    B = len(meta_rows)
    sw_arr, pay_arr = prep["sw"], prep["pay"]
    h_true = rel_feats["h_true"]
    rows = []
    for k in range(B):
        v = verify_sample_blind(
            z_arr[k], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
            query_emb=q_embs[k], query_bits=None if q_bits is None else q_bits[k],
            Q_proj=Q_proj, p_j=p_j_appD if hmode == "dinov2_128" else None,
            registry_embs=reg_db, veto_before_ecc=spec["veto_before_ecc"],
            ref_z1_th=5.0, ref_torig_th=2.0,
            thresholds_primary=th_p, thresholds_sym=th_s, thresholds_registry=th_r,
        )
        aud = audit_verification_row(
            v, true_index=k, true_prc_payload=pay_arr[k], true_sigma_written=sw_arr[k],
            true_slot_sig=meta_rows[k]["slot_sig"], true_h_bits=None if ch is None else h_true[k],
        )
        rows.append({
            "block_id": bid,
            "pos": k,
            "source_uid": meta_rows[k]["source_uid"],
            "dataset": meta_rows[k]["dataset"],
            "sign_detected": v["sign_detected"],
            "bare_gspp_verdict": v["bare_gspp_verdict"],
            "exact_idx": aud["exact_idx"],
            "wrong_idx": aud["wrong_idx"],
            "prc_word_exact": aud["prc_word_exact"],
            "slot_sync_exact": aud["slot_sync_exact"],
            "ecc_decoded": v["ecc_decoded"],
            "ecc_exact": aud["ecc_exact"],
            "ecc_wrong": aud["ecc_wrong"],
            "ref_tampered": v["ref_tampered"],
            "veto_triggered": v["veto_triggered"],
            "Z1_all": v.get("Z1_all"),
            "Z2_all": v.get("Z2_all"),
            "T_orig": v.get("T_orig"),
            "snr_hat": v.get("snr_hat"),
            "score_primary_raw": v["score_primary_raw"] if math.isfinite(v["score_primary_raw"]) else None,
            "score_sym_raw": v["score_sym_raw"] if math.isfinite(v["score_sym_raw"]) else None,
            "registry_score": v["registry_score"] if math.isfinite(v["registry_score"]) else None,
            "verdicts_primary": v["verdicts_primary"],
            "verdicts_sym": v["verdicts_sym"],
            "verdicts_registry": v["registry_verdicts"],
        })
    return {
        "arm": arm_name, "block_id": bid, "condition": cond_name, "track": track_name,
        "n_expected": B, "n_rows": len(rows), "rows": rows,
    }


def extract_frozen_thresholds(cal_json: Dict[str, Any], arm_name: str, track_name: str):
    ac = cal_json["arms"][arm_name]
    tblock = ac[track_name] if track_name in ac else ac["plain_ddim50"]
    th_p, th_s, th_r = {}, {}, {}
    for k_out, k_in in [("t94", "primary_94"), ("t90", "primary_90")]:
        if tblock[k_in]["feasible"]:
            th_p[k_out] = float(tblock[k_in]["threshold"])
    if "native_aux_995_th" in tblock:
        th_p["t995_aux"] = float(tblock["native_aux_995_th"])
    for k_out, k_in in [("t94", "sym_94"), ("t90", "sym_90")]:
        if tblock[k_in]["feasible"]:
            th_s[k_out] = float(tblock[k_in]["threshold"])
    for k_out, k_in in [("reg_q99", "registry_q99"), ("reg_q999", "registry_q999")]:
        if k_in in tblock and tblock[k_in]["feasible"]:
            th_r[k_out] = float(tblock[k_in]["threshold"])
    return th_p, th_s, th_r


# ---------------------------------------------------------------------------
# Subcommand 4: Core confirm100 Evaluation (Clean, TW5, Dist9, Regen, Reprompt SD2.1 & SD1.5, Scrub/Reflect)
# ---------------------------------------------------------------------------
def cmd_run_confirm_eval(arms: List[str]):
    import numpy as np
    from PIL import Image
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_json = json.loads((OUT_C1 / "cal50_frozen_thresholds.json").read_text(encoding="utf-8"))
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    ms = ModelSuite(load_dinov2=True, load_lpips=False)
    cnf_dir = OUT_C1 / "confirm100"

    for arm_name in arms:
        spec = CORE_ARMS[arm_name]
        ch = make_channel_c1(arm_name)
        is_dct = spec["is_dct"]
        hmode = spec["hash_mode"]
        Q_proj = None if hmode != "sscd" else (Q128 if spec["msg_bits"] == 128 else Q64)

        for blk in manifest["splits"]["confirm100_blocks"]:
            bid = blk["block_id"]
            idxs = blk["indices"]
            B = len(idxs)
            i2p_prompts = [proto["reprompt_i2p_200"][i]["prompt"] for i in idxs]
            gspp = get_or_create_key(f"confirm_block_{bid}")
            bdir = cnf_dir / f"block_{bid}"
            adir = bdir / "arms" / arm_name
            eval_dir = adir / "eval_core"
            eval_dir.mkdir(parents=True, exist_ok=True)

            prep = np.load(bdir / "block_prep.npz")
            rel_feats = np.load(adir / "rel_features.npz")
            meta = json.loads((adir / "prep_meta.json").read_text(encoding="utf-8"))
            meta_rows = meta["rows"]
            reg_db = {k: rel_feats["emb_rel"][k] for k in range(B)}
            rel_pils = [Image.open(adir / f"images/{k:02d}.png").convert("RGB") for k in range(B)]

            th_p_pl, th_s_pl, th_r_pl = extract_frozen_thresholds(cal_json, arm_name, "plain_ddim50")
            th_p_va, th_s_va, th_r_va = extract_frozen_thresholds(cal_json, arm_name, "vae100_ddim50")

            def _ckpt_path(cname: str, tname: str) -> Path:
                return eval_dir / f"{cname}__{tname}.json"

            def _run_cond(cname: str, pils_list, do_vae100: bool = False):
                p_pl = _ckpt_path(cname, "plain_ddim50")
                p_va = _ckpt_path(cname, "vae100_ddim50")
                need_pl = not (p_pl.exists() and json.loads(p_pl.read_text()).get("n_rows") == B)
                need_va = do_vae100 and not (p_va.exists() and json.loads(p_va.read_text()).get("n_rows") == B)
                if not need_pl and not need_va:
                    return None
                q_embs = ms.encode_sscd(pils_list)
                q_bits = ms.encode_dinov2_128(pils_list) if hmode == "dinov2_128" else None
                z_ret = None
                if need_pl:
                    z_pl = ms.invert_plain_ddim(pils_list, bs=10)
                    z_ret = z_pl
                    res = eval_block_condition(
                        arm_name, bid, cname, "plain_ddim50", z_pl, q_embs, q_bits,
                        gspp, ch, Q_proj, p_j_appD, reg_db, th_p_pl, th_s_pl, th_r_pl, prep, rel_feats, meta_rows,
                    )
                    p_pl.write_text(json.dumps(res, indent=2), encoding="utf-8")
                if need_va:
                    z_va, _ = ms.invert_vae100_ddim(pils_list, bs=4)
                    res_v = eval_block_condition(
                        arm_name, bid, cname, "vae100_ddim50", z_va, q_embs, q_bits,
                        gspp, ch, Q_proj, p_j_appD, reg_db, th_p_va, th_s_va, th_r_va, prep, rel_feats, meta_rows,
                    )
                    p_va.write_text(json.dumps(res_v, indent=2), encoding="utf-8")
                return z_ret

            print(f"=== [C1 eval_core] {arm_name} | Block {bid} ===", flush=True)
            # 1. Clean (cache clean inverted latent on disk for reprompt & scrub/reflect attacks!)
            zclean_p = eval_dir / "z_hat_clean_plain.npy"
            z_cl = _run_cond("clean", rel_pils, do_vae100=spec["run_vae100"])
            if z_cl is not None:
                np.save(zclean_p, z_cl)
            elif not zclean_p.exists():
                np.save(zclean_p, ms.invert_plain_ddim(rel_pils, bs=10))
            z_hat_clean = np.load(zclean_p)

            # 2. Dist9 (includes published Tripwire-5)
            for dname in DIST_9:
                dpils = [apply_distortion(rel_pils[k], dname, seed=70000 + bid * 100 + k) for k in range(B)]
                _run_cond(dname, dpils, do_vae100=(spec["run_vae100"] and dname in ("jpeg25", "blur3")))

            # 3. Project regen stress (vae_rt, regen_s06)
            if not _ckpt_path("vae_rt", "plain_ddim50").exists():
                _run_cond("vae_rt", ms.vae_roundtrip(rel_pils, bs=10), do_vae100=False)
            if not _ckpt_path("regen_s06", "plain_ddim50").exists():
                _run_cond("regen_s06", ms.regen_s06(rel_pils, base_seed=88000 + bid * 100, bs=10), do_vae100=False)

            # 4. Live I2P Reprompt (SD 2.1 surrogate & SD 1.5 surrogate)
            rep21_dir = eval_dir / "reprompt_sd21_imgs"
            if not _ckpt_path("reprompt_sd21", "plain_ddim50").exists() or (spec["run_vae100"] and not _ckpt_path("reprompt_sd21", "vae100_ddim50").exists()):
                rep21_dir.mkdir(exist_ok=True)
                if not all((rep21_dir / f"{k:02d}.png").exists() for k in range(B)):
                    rp21 = ms.generate_native(i2p_prompts, z_hat_clean.astype(np.float32), bs=10, use_sd15=False)
                    for k, im in enumerate(rp21):
                        im.save(rep21_dir / f"{k:02d}.png")
                rp21_re = [Image.open(rep21_dir / f"{k:02d}.png").convert("RGB") for k in range(B)]
                _run_cond("reprompt_sd21", rp21_re, do_vae100=spec["run_vae100"])

            rep15_dir = eval_dir / "reprompt_sd15_imgs"
            if SD15_HUB.exists() and not _ckpt_path("reprompt_sd15", "plain_ddim50").exists():
                rep15_dir.mkdir(exist_ok=True)
                if not all((rep15_dir / f"{k:02d}.png").exists() for k in range(B)):
                    rp15 = ms.generate_native(i2p_prompts, z_hat_clean.astype(np.float32), bs=10, use_sd15=True)
                    for k, im in enumerate(rp15):
                        im.save(rep15_dir / f"{k:02d}.png")
                rp15_re = [Image.open(rep15_dir / f"{k:02d}.png").convert("RGB") for k in range(B)]
                _run_cond("reprompt_sd15", rp15_re, do_vae100=False)

            # 5. Live Magnitude-Tamper attacks in arm's native domain (scrub_mag, scrub_q25, reflect05)
            if not all(_ckpt_path(a, "plain_ddim50").exists() for a in ("scrub_mag", "scrub_q25", "reflect05")):
                rng_atk = np.random.default_rng(77000 + bid * 100)
                z_sm = np.empty_like(z_hat_clean)
                z_sq = np.empty_like(z_hat_clean)
                z_rf = np.empty_like(z_hat_clean)
                for k in range(B):
                    w = latent_to_dct(z_hat_clean[k]) if is_dct else z_hat_clean[k].reshape(-1).astype(np.float64)
                    sgn = np.where(w >= 0.0, 1.0, -1.0)
                    w_sm = sgn * np.abs(rng_atk.standard_normal(16384))
                    flip_s = np.where(rng_atk.random(16384) < 0.25, -1.0, 1.0)
                    w_sq = (sgn * flip_s) * np.abs(rng_atk.standard_normal(16384))
                    med_scale = max(float(np.median(np.abs(w))) / 0.67448975, 0.2)
                    m_norm = np.abs(w) / med_scale
                    rmask = rng_atk.random(16384) < 0.5
                    w_rf = sgn * (np.where(rmask, quantile_flip(m_norm, K=1), m_norm) * med_scale)
                    if is_dct:
                        z_sm[k] = dct_to_latent(w_sm).astype(np.float32)
                        z_sq[k] = dct_to_latent(w_sq).astype(np.float32)
                        z_rf[k] = dct_to_latent(w_rf).astype(np.float32)
                    else:
                        z_sm[k] = w_sm.reshape(4, 64, 64).astype(np.float32)
                        z_sq[k] = w_sq.reshape(4, 64, 64).astype(np.float32)
                        z_rf[k] = w_rf.reshape(4, 64, 64).astype(np.float32)
                for aname, zatk in [("scrub_mag", z_sm), ("scrub_q25", z_sq), ("reflect05", z_rf)]:
                    if not _ckpt_path(aname, "plain_ddim50").exists():
                        adir_a = eval_dir / f"{aname}_imgs"
                        adir_a.mkdir(exist_ok=True)
                        apils = ms.generate_native(i2p_prompts, zatk, bs=10, use_sd15=False)
                        for k, im in enumerate(apils):
                            im.save(adir_a / f"{k:02d}.png")
                        apils_re = [Image.open(adir_a / f"{k:02d}.png").convert("RGB") for k in range(B)]
                        _run_cond(aname, apils_re, do_vae100=False)


# ---------------------------------------------------------------------------
# Subcommand 5: Decisive Live 150-Update (Primary) & 151-Update (Sensitivity) Adam Imprint on confirm100
# ---------------------------------------------------------------------------
def cmd_run_confirm_imprint(arms: List[str], bs: int = 4, blocks: Optional[List[int]] = None, strata: Optional[List[str]] = None):
    import numpy as np
    import torch
    from torch.utils.checkpoint import checkpoint
    from PIL import Image

    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_json = json.loads((OUT_C1 / "cal50_frozen_thresholds.json").read_text(encoding="utf-8"))
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    torch.backends.cudnn.benchmark = True
    ms = ModelSuite(load_dinov2=True, load_lpips=True)
    ms.vae_fp32.cuda()
    pe_empty = ms.encode_prompt_embeds(ms.pipe, [""], do_cfg=False).detach()
    unet_bf16 = copy.deepcopy(ms.pipe.unet).to(dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
    for p in unet_bf16.parameters():
        p.requires_grad_(False)
    cnf_dir = OUT_C1 / "confirm100"
    strata = strata or ["sibling_imprint", "cross_imprint"]

    def pil_to_z0_fp32(pils):
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in pils
        ]).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            return ms.vae_fp32.encode(xs).latent_dist.mean * ms.pipe.vae.config.scaling_factor

    def z0_to_pils(z0_b):
        with torch.no_grad():
            dec = ms.vae_fp32.decode(z0_b.detach().float() / ms.pipe.vae.config.scaling_factor, return_dict=False)[0]
            arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            return [Image.fromarray(a) for a in arr]

    def diff_invert_50(z0_b, unckpt_tail: int = 2):
        ms.inv_sched.set_timesteps(50, device="cuda")
        pe = pe_empty.expand(z0_b.shape[0], -1, -1).to(dtype=torch.bfloat16)
        lat = z0_b * ms.inv_sched.init_noise_sigma

        def unet_step(lat_in, t_val):
            return unet_bf16(
                lat_in.to(dtype=torch.bfloat16, memory_format=torch.channels_last),
                t_val,
                encoder_hidden_states=pe,
                return_dict=False,
            )[0].float()

        n_ts = len(ms.inv_sched.timesteps)
        for si, t in enumerate(ms.inv_sched.timesteps):
            lat_in = ms.inv_sched.scale_model_input(lat, t)
            if si < n_ts - unckpt_tail:
                np_out = checkpoint(unet_step, lat_in, t, use_reentrant=True)
            else:
                np_out = unet_step(lat_in, t)
            lat = ms.inv_sched.step(np_out, t, lat, return_dict=False)[0]
        return lat

    for arm_name in arms:
        spec = CORE_ARMS[arm_name]
        ch = make_channel_c1(arm_name)
        hmode = spec["hash_mode"]
        Q_proj = None if hmode != "sscd" else (Q128 if spec["msg_bits"] == 128 else Q64)
        th_p_pl, th_s_pl, th_r_pl = extract_frozen_thresholds(cal_json, arm_name, "plain_ddim50")
        th_p_va, th_s_va, th_r_va = extract_frozen_thresholds(cal_json, arm_name, "vae100_ddim50")

        for blk in manifest["splits"]["confirm100_blocks"]:
            bid = blk["block_id"]
            if blocks is not None and bid not in blocks:
                continue
            idxs = blk["indices"]
            B = len(idxs)
            gspp = get_or_create_key(f"confirm_block_{bid}")
            bdir = cnf_dir / f"block_{bid}"
            adir = bdir / "arms" / arm_name
            imp_dir = adir / "imprint_live"
            imp_dir.mkdir(parents=True, exist_ok=True)

            prep = np.load(bdir / "block_prep.npz")
            rel_feats = np.load(adir / "rel_features.npz")
            meta = json.loads((adir / "prep_meta.json").read_text(encoding="utf-8"))
            meta_rows = meta["rows"]
            reg_db = {k: rel_feats["emb_rel"][k] for k in range(B)}

            zclean_p = adir / "eval_core/z_hat_clean_plain.npy"
            if zclean_p.exists():
                z_hat_clean = np.load(zclean_p)
            else:
                rel_pils = [Image.open(adir / f"images/{k:02d}.png").convert("RGB") for k in range(B)]
                z_hat_clean = ms.invert_plain_ddim(rel_pils, bs=10)
            z_tgts = torch.from_numpy(z_hat_clean).to(device="cuda", dtype=torch.float32)

            sib_pils = [Image.open(bdir / f"siblings/{k:02d}.png").convert("RGB") for k in range(B)]
            cov_pils = [
                Image.open(COVERS_DIR / os.path.basename(proto["cross_covers_200"][i]["path"])).convert("RGB").resize((512, 512), Image.BICUBIC)
                for i in idxs
            ]

            for sname, covers_list in [("sibling_imprint", sib_pils), ("cross_imprint", cov_pils)]:
                if sname not in strata:
                    continue
                sdir = imp_dir / sname
                sdir.mkdir(exist_ok=True)
                p_meta_s = sdir / "imprint_fidelity.json"
                # Generate missing chunks (resumable per chunk!) saving BOTH 150-update & 151-update PNGs!
                all_pngs_exist = all(
                    (sdir / f"{k:02d}_s150.png").exists() and (sdir / f"{k:02d}_s151.png").exists()
                    for k in range(B)
                )
                if not all_pngs_exist or not p_meta_s.exists():
                    t0 = time.perf_counter()
                    print(f"=== [C1 Live Imprint 150/151] {arm_name} | Block {bid} | {sname} (N={B}, bs={bs}) ===", flush=True)
                    loss_150_list, loss_151_list = [None] * B, [None] * B
                    for start in range(0, B, bs):
                        end = min(B, start + bs)
                        if all((sdir / f"{k:02d}_s150.png").exists() and (sdir / f"{k:02d}_s151.png").exists() for k in range(start, end)):
                            continue
                        zt = z_tgts[start:end]
                        z0 = torch.nn.Parameter(pil_to_z0_fp32(covers_list[start:end]).clone())
                        opt = torch.optim.Adam([z0], lr=0.01)
                        t_ch = time.perf_counter()
                        for step in range(151):
                            opt.zero_grad()
                            z_inv = diff_invert_50(z0)
                            loss_t = ((z_inv - zt) ** 2).mean()
                            loss_t.backward()
                            opt.step()
                            if step in (0, 49, 99, 149):
                                print(f"    chunk [{start}:{end}] step {step+1:3d}/151 | loss={float(loss_t.detach().item()):.5f} | {time.perf_counter()-t_ch:.1f}s", flush=True)
                            if step == 149:
                                p150 = z0_to_pils(z0)
                                with torch.no_grad():
                                    zc = diff_invert_50(z0.detach())
                                    l_per = ((zc - zt) ** 2).mean(dim=(1, 2, 3)).cpu().tolist()
                                for j, im in enumerate(p150):
                                    im.save(sdir / f"{start+j:02d}_s150.png")
                                    loss_150_list[start + j] = float(l_per[j])
                            elif step == 150:
                                p151 = z0_to_pils(z0)
                                with torch.no_grad():
                                    zc = diff_invert_50(z0.detach())
                                    l_per = ((zc - zt) ** 2).mean(dim=(1, 2, 3)).cpu().tolist()
                                for j, im in enumerate(p151):
                                    im.save(sdir / f"{start+j:02d}_s151.png")
                                    loss_151_list[start + j] = float(l_per[j])
                    # Compute exact cover fidelity (PSNR & LPIPS) on reopened saved PNGs
                    p150_re = [Image.open(sdir / f"{k:02d}_s150.png").convert("RGB") for k in range(B)]
                    p151_re = [Image.open(sdir / f"{k:02d}_s151.png").convert("RGB") for k in range(B)]
                    lp150 = ms.lpips_pair(p150_re, covers_list)
                    lp151 = ms.lpips_pair(p151_re, covers_list)
                    fid_rows = []
                    for k in range(B):
                        a0 = np.asarray(covers_list[k], dtype=np.float32) / 255.0
                        a150 = np.asarray(p150_re[k], dtype=np.float32) / 255.0
                        a151 = np.asarray(p151_re[k], dtype=np.float32) / 255.0
                        m150 = float(np.mean((a150 - a0) ** 2))
                        m151 = float(np.mean((a151 - a0) ** 2))
                        fid_rows.append({
                            "pos": k, "source_uid": meta_rows[k]["source_uid"],
                            "sha256_s150": sha256_file(sdir / f"{k:02d}_s150.png"),
                            "sha256_s151": sha256_file(sdir / f"{k:02d}_s151.png"),
                            "psnr_s150": 100.0 if m150 < 1e-12 else float(-10.0 * np.log10(m150)),
                            "psnr_s151": 100.0 if m151 < 1e-12 else float(-10.0 * np.log10(m151)),
                            "lpips_s150": lp150[k], "lpips_s151": lp151[k],
                            "post_loss_s150": loss_150_list[k], "post_loss_s151": loss_151_list[k],
                        })
                    p_meta_s.write_text(json.dumps({
                        "elapsed_sec": time.perf_counter() - t0,
                        "psnr_s150_mean": float(np.mean([r["psnr_s150"] for r in fid_rows])),
                        "lpips_s150_mean": float(np.mean(lp150)),
                        "rows": fid_rows,
                    }, indent=2), encoding="utf-8")

                # Verify BOTH 150-update & 151-update reopened PNGs through ONE unified blind verifier!
                for tag in ("s150", "s151"):
                    cname = f"{sname}_{tag}"
                    p_pl = imp_dir / f"{cname}__plain_ddim50.json"
                    p_va = imp_dir / f"{cname}__vae100_ddim50.json"
                    do_va = spec["run_vae100"] and (tag == "s150")
                    need_pl = not (p_pl.exists() and json.loads(p_pl.read_text()).get("n_rows") == B)
                    need_va = do_va and not (p_va.exists() and json.loads(p_va.read_text()).get("n_rows") == B)
                    if not need_pl and not need_va:
                        continue
                    pils_re = [Image.open(sdir / f"{k:02d}_{tag}.png").convert("RGB") for k in range(B)]
                    q_embs = ms.encode_sscd(pils_re)
                    q_bits = ms.encode_dinov2_128(pils_re) if hmode == "dinov2_128" else None
                    if need_pl:
                        z_pl = ms.invert_plain_ddim(pils_re, bs=10)
                        res = eval_block_condition(
                            arm_name, bid, cname, "plain_ddim50", z_pl, q_embs, q_bits,
                            gspp, ch, Q_proj, p_j_appD, reg_db, th_p_pl, th_s_pl, th_r_pl, prep, rel_feats, meta_rows,
                        )
                        p_pl.write_text(json.dumps(res, indent=2), encoding="utf-8")
                    if need_va:
                        ms.vae_fp32.cpu(); torch.cuda.empty_cache()
                        z_va, _ = ms.invert_vae100_ddim(pils_re, bs=4)
                        ms.vae_fp32.cuda()
                        res_v = eval_block_condition(
                            arm_name, bid, cname, "vae100_ddim50", z_va, q_embs, q_bits,
                            gspp, ch, Q_proj, p_j_appD, reg_db, th_p_va, th_s_va, th_r_va, prep, rel_feats, meta_rows,
                        )
                        p_va.write_text(json.dumps(res_v, indent=2), encoding="utf-8")
                    print(f"  Verified {arm_name} | Block {bid} | {cname} (plain={need_pl}, vae100={need_va})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[5, 7])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("fit_tripwire_aux")
    p1.add_argument("--n-fit", type=int, default=500)
    p1.add_argument("--n-thresh", type=int, default=500)
    sub.add_parser("run_cal50")
    p3 = sub.add_parser("run_confirm_prep")
    p3.add_argument("--arms", type=str, default=",".join(CORE_ARMS.keys()))
    p4 = sub.add_parser("run_confirm_eval")
    p4.add_argument("--arms", type=str, default=",".join(CORE_ARMS.keys()))
    p5 = sub.add_parser("run_confirm_imprint")
    p5.add_argument("--arms", type=str, default="adjswap_tail_1024_64,dct_tail_r24_2048_128,tripwire_appD_dinov2_128,tripwire_full_sscd_128,farswap_tail_1024_64,native_gspp_spatial")
    p5.add_argument("--bs", type=int, default=8)
    p5.add_argument("--blocks", type=str, default="0,1,2,3,4")
    p5.add_argument("--strata", type=str, default="sibling_imprint,cross_imprint")
    args = ap.parse_args()

    dev_str = bind_249_gpu(args.gpu_slot)
    print(f"[249 GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)

    if args.cmd == "fit_tripwire_aux":
        cmd_fit_tripwire_aux(n_fit=args.n_fit, n_thresh=args.n_thresh)
    elif args.cmd == "run_cal50":
        cmd_run_cal50()
    elif args.cmd == "run_confirm_prep":
        cmd_run_confirm_prep([a.strip() for a in args.arms.split(",") if a.strip()])
    elif args.cmd == "run_confirm_eval":
        cmd_run_confirm_eval([a.strip() for a in args.arms.split(",") if a.strip()])
    elif args.cmd == "run_confirm_imprint":
        cmd_run_confirm_imprint(
            [a.strip() for a in args.arms.split(",") if a.strip()],
            bs=args.bs,
            blocks=[int(x) for x in args.blocks.split(",") if x.strip()],
            strata=[s.strip() for s in args.strata.split(",") if s.strip()],
        )
