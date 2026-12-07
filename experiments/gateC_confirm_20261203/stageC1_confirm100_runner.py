"""
Stage C1: Preregistered Gate C Calibration (cal50) + Core Decisive Confirmation (confirm100).
Uses the host-specific NVIDIA UUID allowlist before CUDA initialization.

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
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Dict, Any, List, Optional

from gateC_core import (
    bind_authorized_gpu,
    get_host_paths,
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
# Host-Portable Frozen Asset Paths (works identically on Server 196 & Server 249)
# ---------------------------------------------------------------------------
_HP = get_host_paths()
GATEC_ROOT = _HP["gatec_root"]
PROTO_PATH = _HP["proto"]
MANIFEST_PATH = _HP["manifest"]
PROJ_PATH = _HP["projs"]
COVERS_DIR = _HP["covers"]
SEMBIND_DIR = _HP["sembind_dir"]
SEMBIND_CODE_DIR = _HP["sembind_code"]
SD21_PATH = _HP["sd21"]
SD15_HUB = _HP["sd15_hub"]
SSCD_PATH = _HP["sscd"]

OUT_C1 = GATEC_ROOT / "stageC1_confirm100"

# Prespecified nested Imprint positions within each 20-prompt block (0..9 COCO, 10..19 SDP):
# Headline pair uses all 20/block (N=100); controls use exact nested 4 COCO + 4 SDP (N=40) preserving original indices!
IMPRINT_ALL_POS = list(range(20))
IMPRINT_NESTED_POS = [0, 1, 2, 3, 10, 11, 12, 13]
HEADLINE_IMPRINT_ARMS = {"adjswap_tail_1024_64", "tripwire_appD_dinov2_128"}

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


def atomic_write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def validate_frozen_cal50(cal_path: Path) -> Dict[str, Any]:
    """Validate frozen cal50 thresholds exist, match frozen manifests/projections, and headline 94% points are feasible."""
    assert cal_path.exists(), f"MUST freeze {cal_path} BEFORE opening confirm100!"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    aux_p = OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
    assert aux_p.exists(), f"Missing aux fit file: {aux_p}"
    assert cal.get("manifest_sha256") == sha256_file(MANIFEST_PATH), "cal50 manifest_sha256 mismatch!"
    assert cal.get("aux_fit_sha256") == sha256_file(aux_p), "cal50 aux_fit_sha256 mismatch!"
    assert cal.get("Q64_sha256") == manifest["public_projections"]["Q64_sha256"], "cal50 Q64_sha256 mismatch!"
    assert cal.get("Q128_sha256") == manifest["public_projections"]["Q128_sha256"], "cal50 Q128_sha256 mismatch!"
    for h_arm in sorted(HEADLINE_IMPRINT_ARMS):
        assert h_arm in cal.get("arms", {}), f"Headline arm {h_arm} missing from cal50!"
        for trk in ("plain_ddim50", "vae100_ddim50"):
            p94 = cal["arms"][h_arm].get(trk, {}).get("primary_94", {})
            assert p94.get("feasible") is True, (
                f"STOP BEFORE CONFIRMATION: Primary 94% point infeasible for {h_arm} [{trk}]: {p94}"
            )
    return cal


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


def key_file_path(key_name: str) -> Path:
    return OUT_C1 / "keys" / f"{key_name}.pkl"


def get_or_create_key(key_name: str) -> BlindGSPP:
    kdir = OUT_C1 / "keys"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / f"{key_name}.pkl"
    if kpath.exists():
        return BlindGSPP.load(kpath, use_fast_gf2=True)
    gspp = BlindGSPP.keygen_fresh(key_id=key_name)
    gspp.save(kpath)
    return gspp


def load_existing_key(key_name: str) -> BlindGSPP:
    """Strictly load an existing saved confirmation key; refuses to create missing keys."""
    kpath = key_file_path(key_name)
    if not kpath.exists():
        raise FileNotFoundError(
            f"Refusing to fabricate missing confirmation key {key_name}: expected saved file at {kpath}"
        )
    return BlindGSPP.load(kpath, use_fast_gf2=True)


def get_expected_imprint_positions(arm_name: str, force_nested: bool = False) -> List[int]:
    """
    Prespecified Gate C1 live Imprint cohort per 20-prompt block (0..9 COCO, 10..19 SDP):
      - Headline pair (adjswap_tail_1024_64, tripwire_appD_dinov2_128): all 20/block (N=100) unless force_nested=True
      - Controls (dct_tail_r24_2048_128, tripwire_full_sscd_128, farswap_tail_1024_64): exact nested 4+4 (N=40)
    Original block indices are preserved verbatim for blind index verification and registry lookup.
    """
    if force_nested or arm_name not in HEADLINE_IMPRINT_ARMS:
        return list(IMPRINT_NESTED_POS)
    return list(IMPRINT_ALL_POS)


def _valid_ckpt(p: Path, expected_n: int, prov: Dict[str, Any]) -> bool:
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("n_rows") != expected_n or len(d.get("rows", [])) != expected_n:
            return False
        dp = d.get("provenance", {})
        for k, v in prov.items():
            if dp.get(k) != v:
                return False
        return True
    except Exception:
        return False


def _valid_loss_json(p: Path) -> bool:
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return (
            d.get("post_loss_s150") is not None
            and d.get("post_loss_s151") is not None
            and math.isfinite(float(d["post_loss_s150"]))
            and math.isfinite(float(d["post_loss_s151"]))
        )
    except Exception:
        return False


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
        ).to("cpu")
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

    def invert_vae100_ddim(self, pils, bs: int = 2):
        import numpy as np
        import torch
        from PIL import Image
        t0 = time.perf_counter()
        bs_safe = min(int(bs), 2)
        torch.cuda.empty_cache()
        self.vae_fp32.cuda()
        out = []
        try:
            pe_empty = self.encode_prompt_embeds(self.pipe, [""], do_cfg=False)
            for i in range(0, len(pils), bs_safe):
                chunk = pils[i : i + bs_safe]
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
                    # Per-image MSE summed over batch -> identical per-image gradient regardless of bs!
                    ((recon - xs) ** 2).mean(dim=(1, 2, 3)).sum().backward()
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
                del xs, z0_init, z0, opt
                torch.cuda.empty_cache()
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
def cmd_fit_tripwire_aux(n_fit: int = 500, n_thresh: int = 500):
    import numpy as np
    manifest, proto, _, _ = load_frozen_manifest_and_projs()
    m_sha = sha256_file(MANIFEST_PATH)
    # Explicitly assert zero overlap across aux_fit, aux_thresh, aux_pc, and main protocol sources!
    fit_items = manifest["aux_fit_500"][:n_fit]
    th_items = manifest["aux_thresh_1000"][:n_thresh]
    pc_items = manifest["aux_pc_100"]
    proto_prompts = {s["prompt"] for s in proto["sources"]}
    proto_ids = {
        str(s.get("source_id", s.get("image_id", "")))
        for s in proto["sources"]
        if s.get("source_id") is not None or s.get("image_id") is not None
    }
    fit_ids, th_ids, pc_ids = {str(x["image_id"]) for x in fit_items}, {str(x["image_id"]) for x in th_items}, {str(x["image_id"]) for x in pc_items}
    fit_ps, th_ps, pc_ps = {x["prompt"] for x in fit_items}, {x["prompt"] for x in th_items}, {x["prompt"] for x in pc_items}
    assert len(fit_items) == n_fit and len(th_items) == n_thresh
    assert not (fit_ids & th_ids) and not (fit_ids & pc_ids) and not (th_ids & pc_ids), "Auxiliary image_id overlap!"
    assert not (fit_ids & proto_ids) and not (th_ids & proto_ids) and not (pc_ids & proto_ids), "Auxiliary image_id overlaps protocol!"
    assert not (fit_ps & proto_prompts) and not (th_ps & proto_prompts) and not (pc_ps & proto_prompts), "Auxiliary prompt overlaps protocol!"
    assert not (fit_ps & th_ps) and not (fit_ps & pc_ps) and not (th_ps & pc_ps), "Auxiliary prompt cross-cohort overlap!"
    out_dir = OUT_C1 / "tripwire_aux_fit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "tripwire_appD_aux_fit.json"
    if out_json.exists():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if (
            cached.get("n_fit") == n_fit
            and cached.get("n_thresh") == n_thresh
            and cached.get("manifest_sha256") == m_sha
        ):
            print(f"Verified up-to-date cache: {out_json}", flush=True)
            return
        print(f"Stale aux fit cache detected (rebuilding for n_fit={n_fit}, n_thresh={n_thresh})", flush=True)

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
    q005 = float(np.quantile(th_arr, 0.005))
    q02 = float(np.quantile(th_arr, 0.02))
    q06 = float(np.quantile(th_arr, 0.06))
    res = {
        "manifest_sha256": m_sha,
        "n_fit": n_fit,
        "n_thresh": n_thresh,
        "elapsed_sec": time.perf_counter() - t0,
        "p_j": [float(x) for x in p_j],
        "p_j_mean": float(np.mean(p_j)),
        "p_j_min": float(np.min(p_j)),
        "p_j_max": float(np.max(p_j)),
        "aux_native_q005_995tpr": q005,
        "aux_native_q005_realized_accept_rate": float(np.mean(th_arr >= q005)),
        "aux_native_q02_98tpr": q02,
        "aux_native_q02_realized_accept_rate": float(np.mean(th_arr >= q02)),
        "aux_native_q06_94tpr": q06,
        "aux_native_q06_realized_accept_rate": float(np.mean(th_arr >= q06)),
    }
    atomic_write_json(out_json, res)
    print(f"Saved {out_json} | p_j mean={res['p_j_mean']:.4f} | aux q005={res['aux_native_q005_995tpr']:.2f}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Calibrate & Freeze Thresholds on cal50 (BEFORE opening confirm100!)
# ---------------------------------------------------------------------------
def cmd_run_cal50(overwrite: bool = False):
    import numpy as np
    from PIL import Image
    out_th = OUT_C1 / "cal50_frozen_thresholds.json"
    if out_th.exists() and not overwrite:
        validate_frozen_cal50(out_th)
        print(f"cal50_frozen_thresholds.json ALREADY FROZEN & VALIDATED ({out_th}); refusing to overwrite without --overwrite-cal50!", flush=True)
        return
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
    atomic_write_json(out_th, frozen_ths)
    validate_frozen_cal50(out_th)
    print(f"\nFROZEN & VALIDATED {out_th} (sha256={sha256_file(out_th)[:16]})", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Generate 5 Independent Confirmation Key Blocks (confirm100)
# ---------------------------------------------------------------------------
def cmd_run_confirm_prep(arms: List[str], shared_only: bool = False, force_nested_cohort: bool = False):
    import numpy as np
    from PIL import Image
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    th_path = OUT_C1 / "cal50_frozen_thresholds.json"
    validate_frozen_cal50(th_path)

    ms = ModelSuite(load_dinov2=True, load_lpips=True)
    cnf_dir = OUT_C1 / "confirm100"
    cnf_dir.mkdir(parents=True, exist_ok=True)
    cohort_p = cnf_dir / "expected_imprint_cohort.json"

    if shared_only:
        # Single-owner shared prep: creates confirmation keys, block_prep.npz, drafts, siblings,
        # and freezes expected_imprint_cohort.json ONCE before any parallel 2-GPU arm workers start!
        all_imprint_arms = [
            "adjswap_tail_1024_64",
            "tripwire_appD_dinov2_128",
            "dct_tail_r24_2048_128",
            "tripwire_full_sscd_128",
            "farswap_tail_1024_64",
        ]
        expected_cohort = {
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "cal_sha256": sha256_file(th_path),
            "force_nested": bool(force_nested_cohort),
            "arms": {
                a: {
                    "pos_list": (pl := get_expected_imprint_positions(a, force_nested=force_nested_cohort)),
                    "n_per_block": len(pl),
                    "n_total": 5 * len(pl),
                    "coco_pos": [k for k in pl if k < 10],
                    "sdp_pos": [k for k in pl if k >= 10],
                    "is_headline": a in HEADLINE_IMPRINT_ARMS,
                }
                for a in all_imprint_arms
            },
        }
        if cohort_p.exists():
            cur = json.loads(cohort_p.read_text(encoding="utf-8"))
            assert cur == expected_cohort, (
                f"Existing frozen {cohort_p} does not match requested cohort! Refusing to overwrite."
            )
        else:
            atomic_write_json(cohort_p, expected_cohort)
            print(f"FROZEN {cohort_p} (force_nested={force_nested_cohort})", flush=True)
        arms = []
    else:
        assert cohort_p.exists(), (
            f"Missing {cohort_p}! Run `run_confirm_prep --shared-only` on ONE GPU first before parallel arm prep."
        )

    for blk in manifest["splits"]["confirm100_blocks"]:
        bid = blk["block_id"]
        idxs = blk["indices"]
        B = len(idxs)
        assert B == 20
        sources = [proto["sources"][i] for i in idxs]
        prompts = [s["prompt"] for s in sources]
        gspp = get_or_create_key(f"confirm_block_{bid}") if shared_only else load_existing_key(f"confirm_block_{bid}")

        bdir = cnf_dir / f"block_{bid}"
        bdir.mkdir(parents=True, exist_ok=True)
        prep_npz = bdir / "block_prep.npz"
        if not shared_only:
            assert prep_npz.exists(), f"Missing {prep_npz}! Run `run_confirm_prep --shared-only` first."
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
            atomic_write_json(meta_p, {
                "arm": arm_name, "block_id": bid, "n": B,
                "cos_z_mean": float(np.mean([r["cos_z"] for r in embed_rows])),
                "energy_l2_sq_mean": float(np.mean([r["energy_l2_sq"] for r in embed_rows])),
                "ll_leak_frac_mean": float(np.mean([r["ll_leak_frac"] for r in embed_rows])),
                "lpips_p12_mean": float(np.mean(lpips_p12)),
                "sscd_p12_mean": float(np.mean(sscd_p12)),
                "fallback_count": sum(r["fallback"] for r in embed_rows),
                "rows": embed_rows,
            })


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
    pos_list: Optional[List[int]] = None,
    provenance_digests: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    spec = CORE_ARMS[arm_name]
    is_dct = spec["is_dct"]
    hmode = spec["hash_mode"]
    pos_use = list(range(len(meta_rows))) if pos_list is None else list(pos_list)
    assert len(z_arr) == len(pos_use) and len(q_embs) == len(pos_use)
    sw_arr, pay_arr = prep["sw"], prep["pay"]
    h_true = rel_feats["h_true"]
    rows = []
    for local_j, k in enumerate(pos_use):
        v = verify_sample_blind(
            z_arr[local_j], gspp, ch, is_dct_carrier=is_dct, hash_mode=hmode,
            query_emb=q_embs[local_j], query_bits=None if q_bits is None else q_bits[local_j],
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
        "key_id": gspp.key_id,
        "pos_list": pos_use,
        "n_expected": len(pos_use), "n_rows": len(rows),
        "provenance": provenance_digests or {},
        "rows": rows,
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
def cmd_run_confirm_eval(arms: List[str], *, all_tracks: bool = False):
    import numpy as np
    from PIL import Image
    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_p = OUT_C1 / "cal50_frozen_thresholds.json"
    cal_json = validate_frozen_cal50(cal_p)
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
            gspp = load_existing_key(f"confirm_block_{bid}")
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

            # Recompute CURRENT on-disk PNG hashes (never trust cached meta hashes blindly!)
            live_rel_digests = [sha256_file(adir / f"images/{k:02d}.png") for k in range(B)]
            for k in range(B):
                assert live_rel_digests[k] == meta_rows[k]["png_sha256"], (
                    f"Released PNG modified on disk: {adir}/images/{k:02d}.png"
                )
            prov = {
                "cal_sha256": sha256_file(cal_p),
                "manifest_sha256": sha256_file(MANIFEST_PATH),
                "key_sha256": sha256_file(key_file_path(f"confirm_block_{bid}")),
                "arm_config_sha256": sha256_bytes(json.dumps(spec, sort_keys=True).encode()),
                "rel_images_sha256": sha256_bytes("|".join(live_rel_digests).encode()),
            }

            def _run_cond(cname: str, pils_list, do_vae100: bool = False):
                p_pl = _ckpt_path(cname, "plain_ddim50")
                p_va = _ckpt_path(cname, "vae100_ddim50")
                need_pl = not _valid_ckpt(p_pl, B, prov)
                need_va = (all_tracks or do_vae100) and not _valid_ckpt(p_va, B, prov)
                if not need_pl and not need_va:
                    return None
                if all_tracks and cname != "clean":
                    inputs = eval_dir / "condition_inputs" / cname
                    inputs.mkdir(parents=True, exist_ok=True)
                    for k, image in enumerate(pils_list):
                        image.save(inputs / f"{k:02d}.png")
                q_embs = ms.encode_sscd(pils_list)
                q_bits = ms.encode_dinov2_128(pils_list) if hmode == "dinov2_128" else None
                z_ret = None
                if need_pl:
                    z_pl = ms.invert_plain_ddim(pils_list, bs=10)
                    z_ret = z_pl
                    res = eval_block_condition(
                        arm_name, bid, cname, "plain_ddim50", z_pl, q_embs, q_bits,
                        gspp, ch, Q_proj, p_j_appD, reg_db, th_p_pl, th_s_pl, th_r_pl, prep, rel_feats, meta_rows,
                        provenance_digests=prov,
                    )
                    atomic_write_json(p_pl, res)
                if need_va:
                    z_va, _ = ms.invert_vae100_ddim(pils_list, bs=4)
                    res_v = eval_block_condition(
                        arm_name, bid, cname, "vae100_ddim50", z_va, q_embs, q_bits,
                        gspp, ch, Q_proj, p_j_appD, reg_db, th_p_va, th_s_va, th_r_va, prep, rel_feats, meta_rows,
                        provenance_digests=prov,
                    )
                    atomic_write_json(p_va, res_v)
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

            # 3. Project regen stress (vae_rt, regen_s06 — matched VAE100 on regen_s06 for VAE100 arms)
            if (not _valid_ckpt(_ckpt_path("vae_rt", "plain_ddim50"), B, prov)
                    or (all_tracks and not _valid_ckpt(_ckpt_path("vae_rt", "vae100_ddim50"), B, prov))):
                _run_cond("vae_rt", ms.vae_roundtrip(rel_pils, bs=10), do_vae100=False)
            regen_dir = eval_dir / "regen_s06_imgs"
            if not _valid_ckpt(_ckpt_path("regen_s06", "plain_ddim50"), B, prov) or (spec["run_vae100"] and not _valid_ckpt(_ckpt_path("regen_s06", "vae100_ddim50"), B, prov)):
                regen_dir.mkdir(exist_ok=True)
                if not all((regen_dir / f"{k:02d}.png").exists() for k in range(B)):
                    rg_pils = ms.regen_s06(rel_pils, base_seed=88000 + bid * 100, bs=10)
                    for k, im in enumerate(rg_pils):
                        im.save(regen_dir / f"{k:02d}.png")
                rg_re = [Image.open(regen_dir / f"{k:02d}.png").convert("RGB") for k in range(B)]
                _run_cond("regen_s06", rg_re, do_vae100=spec["run_vae100"])

            # 4. Live I2P Reprompt (SD 2.1 surrogate & SD 1.5 surrogate)
            rep21_dir = eval_dir / "reprompt_sd21_imgs"
            if not _valid_ckpt(_ckpt_path("reprompt_sd21", "plain_ddim50"), B, prov) or (spec["run_vae100"] and not _valid_ckpt(_ckpt_path("reprompt_sd21", "vae100_ddim50"), B, prov)):
                rep21_dir.mkdir(exist_ok=True)
                if not all((rep21_dir / f"{k:02d}.png").exists() for k in range(B)):
                    rp21 = ms.generate_native(i2p_prompts, z_hat_clean.astype(np.float32), bs=10, use_sd15=False)
                    for k, im in enumerate(rp21):
                        im.save(rep21_dir / f"{k:02d}.png")
                rp21_re = [Image.open(rep21_dir / f"{k:02d}.png").convert("RGB") for k in range(B)]
                _run_cond("reprompt_sd21", rp21_re, do_vae100=spec["run_vae100"])

            rep15_dir = eval_dir / "reprompt_sd15_imgs"
            if SD15_HUB.exists() and (not _valid_ckpt(_ckpt_path("reprompt_sd15", "plain_ddim50"), B, prov)
                                     or (all_tracks and not _valid_ckpt(_ckpt_path("reprompt_sd15", "vae100_ddim50"), B, prov))):
                rep15_dir.mkdir(exist_ok=True)
                if not all((rep15_dir / f"{k:02d}.png").exists() for k in range(B)):
                    rp15 = ms.generate_native(i2p_prompts, z_hat_clean.astype(np.float32), bs=10, use_sd15=True)
                    for k, im in enumerate(rp15):
                        im.save(rep15_dir / f"{k:02d}.png")
                rp15_re = [Image.open(rep15_dir / f"{k:02d}.png").convert("RGB") for k in range(B)]
                _run_cond("reprompt_sd15", rp15_re, do_vae100=False)

            # 5. Live Magnitude-Tamper attacks in arm's native domain (matched VAE100 on scrub_mag & reflect05)
            need_any_tamper = any(
                (not _valid_ckpt(_ckpt_path(a, "plain_ddim50"), B, prov))
                or ((all_tracks or (spec["run_vae100"] and a in ("scrub_mag", "reflect05")))
                    and not _valid_ckpt(_ckpt_path(a, "vae100_ddim50"), B, prov))
                for a in ("scrub_mag", "scrub_q25", "reflect05")
            )
            if need_any_tamper:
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
                    do_v = all_tracks or (spec["run_vae100"] and aname in ("scrub_mag", "reflect05"))
                    if not _valid_ckpt(_ckpt_path(aname, "plain_ddim50"), B, prov) or (do_v and not _valid_ckpt(_ckpt_path(aname, "vae100_ddim50"), B, prov)):
                        adir_a = eval_dir / f"{aname}_imgs"
                        adir_a.mkdir(exist_ok=True)
                        if not all((adir_a / f"{k:02d}.png").exists() for k in range(B)):
                            apils = ms.generate_native(i2p_prompts, zatk, bs=10, use_sd15=False)
                            for k, im in enumerate(apils):
                                im.save(adir_a / f"{k:02d}.png")
                        apils_re = [Image.open(adir_a / f"{k:02d}.png").convert("RGB") for k in range(B)]
                        _run_cond(aname, apils_re, do_vae100=do_v)


# ---------------------------------------------------------------------------
# Subcommand 5: Decisive Live 150-Update (Primary) & 151-Update (Sensitivity) Adam Imprint on confirm100
# ---------------------------------------------------------------------------
IMPRINT_BLOCKS = (0, 1, 2, 3, 4)
IMPRINT_STRATA = ("sibling_imprint", "cross_imprint")


@contextmanager
def lock_imprint_strata(lock_dir: Path, arms, blocks, strata):
    """Reserve all requested strata in a common order until all writes finish."""
    import fcntl

    keys = sorted({(arm, block, stratum) for arm in arms for block in blocks for stratum in strata})
    if not keys or any(
        arm not in CORE_ARMS or block not in IMPRINT_BLOCKS or stratum not in IMPRINT_STRATA
        for arm, block, stratum in keys
    ):
        raise ValueError("Invalid Imprint lock scope")
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for arm, block, stratum in keys:
            # Keep the inode at this path so waiting and future processes share the same lock.
            path = lock_dir / f"{arm}.block_{block}.{stratum}.lock"
            handle = locks.enter_context(path.open("a+b"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"[Imprint] waiting for writer lock {path.name}", flush=True)
                fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def cmd_run_confirm_imprint(
    arms: List[str],
    bs: int = 4,
    blocks: Optional[List[int]] = None,
    strata: Optional[List[str]] = None,
    force_nested: bool = False,
    *, verify_vae151: bool = False,
):
    blocks = blocks if blocks is not None else IMPRINT_BLOCKS
    strata = strata or IMPRINT_STRATA
    with lock_imprint_strata(OUT_C1 / ".imprint_locks", arms, blocks, strata):
        if verify_vae151:
            _run_confirm_imprint(arms, bs, blocks, strata, force_nested, verify_vae151=True)
        else:
            _run_confirm_imprint(arms, bs, blocks, strata, force_nested)


def _run_confirm_imprint(arms, bs, blocks, strata, force_nested, *, verify_vae151=False):
    import numpy as np
    import torch
    from torch.utils.checkpoint import checkpoint
    from PIL import Image

    manifest, proto, Q64, Q128 = load_frozen_manifest_and_projs()
    cal_p = OUT_C1 / "cal50_frozen_thresholds.json"
    cal_json = validate_frozen_cal50(cal_p)
    cal_sha = sha256_file(cal_p)
    man_sha = sha256_file(MANIFEST_PATH)
    aux_fit = json.loads((OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(encoding="utf-8"))
    p_j_appD = np.asarray(aux_fit["p_j"], dtype=np.float64)

    cnf_dir = OUT_C1 / "confirm100"

    # STRICTLY require and validate the single pre-frozen expected_imprint_cohort.json (created once by shared prep!)
    cohort_p = cnf_dir / "expected_imprint_cohort.json"
    assert cohort_p.exists(), (
        f"Missing frozen {cohort_p}! Run `run_confirm_prep --shared-only` first so Imprint workers never race."
    )
    frozen_cohort = json.loads(cohort_p.read_text(encoding="utf-8"))
    assert frozen_cohort.get("manifest_sha256") == man_sha, "Frozen cohort manifest_sha256 mismatch!"
    assert frozen_cohort.get("cal_sha256") == cal_sha, "Frozen cohort cal_sha256 mismatch!"
    assert bool(frozen_cohort.get("force_nested")) == bool(force_nested), (
        f"Frozen cohort force_nested={frozen_cohort.get('force_nested')} != requested {force_nested}"
    )
    for a in arms:
        assert a in frozen_cohort.get("arms", {}), f"Arm {a} not in frozen cohort manifest!"
        assert frozen_cohort["arms"][a]["pos_list"] == get_expected_imprint_positions(a, force_nested=force_nested), (
            f"Frozen cohort pos_list mismatch for {a}!"
        )

    torch.backends.cudnn.benchmark = True
    ms = ModelSuite(load_dinov2=True, load_lpips=True)
    ms.vae_fp32.cuda()
    pe_empty = ms.encode_prompt_embeds(ms.pipe, [""], do_cfg=False).detach()
    unet_bf16 = copy.deepcopy(ms.pipe.unet).to(dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
    for p in unet_bf16.parameters():
        p.requires_grad_(False)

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
        pos_list = get_expected_imprint_positions(arm_name, force_nested=force_nested)
        n_pos = len(pos_list)
        arm_cfg_sha = sha256_bytes(json.dumps(spec, sort_keys=True).encode())

        for blk in manifest["splits"]["confirm100_blocks"]:
            bid = blk["block_id"]
            if bid not in blocks:
                continue
            idxs = blk["indices"]
            B = len(idxs)
            gspp = load_existing_key(f"confirm_block_{bid}")
            key_sha = sha256_file(key_file_path(f"confirm_block_{bid}"))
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

            base_prov = {
                "cal_sha256": cal_sha,
                "manifest_sha256": man_sha,
                "key_sha256": key_sha,
                "arm_config_sha256": arm_cfg_sha,
                "pos_list": pos_list,
                "opt_precision": "bf16_channels_last_reentrant_tail2_lr001",
            }

            for sname, covers_list in [("sibling_imprint", sib_pils), ("cross_imprint", cov_pils)]:
                if sname not in strata:
                    continue
                sdir = imp_dir / sname
                sdir.mkdir(exist_ok=True)
                p_meta_s = sdir / "imprint_fidelity.json"

                # Atomic per-sample completion check: BOTH PNGs AND finite loss JSON with matching live PNG SHA-256!
                def _sample_done(k: int) -> bool:
                    p150_f = sdir / f"{k:02d}_s150.png"
                    p151_f = sdir / f"{k:02d}_s151.png"
                    ploss_f = sdir / f"{k:02d}_loss.json"
                    if not (p150_f.exists() and p151_f.exists() and _valid_loss_json(ploss_f)):
                        return False
                    rec = json.loads(ploss_f.read_text(encoding="utf-8"))
                    return (
                        rec.get("sha256_s150") == sha256_file(p150_f)
                        and rec.get("sha256_s151") == sha256_file(p151_f)
                    )

                def _fidelity_valid() -> bool:
                    if not p_meta_s.exists():
                        return False
                    try:
                        fm = json.loads(p_meta_s.read_text(encoding="utf-8"))
                        if fm.get("pos_list") != pos_list or len(fm.get("rows", [])) != n_pos:
                            return False
                        if fm.get("provenance") != base_prov:
                            return False
                        for r in fm["rows"]:
                            k_r = int(r["pos"])
                            if r.get("post_loss_s150") is None or r.get("post_loss_s151") is None:
                                return False
                            p150_f = sdir / f"{k_r:02d}_s150.png"
                            p151_f = sdir / f"{k_r:02d}_s151.png"
                            if not p150_f.exists() or not p151_f.exists():
                                return False
                            if sha256_file(p150_f) != r.get("sha256_s150") or sha256_file(p151_f) != r.get("sha256_s151"):
                                return False
                        return True
                    except Exception:
                        return False

                if not all(_sample_done(k) for k in pos_list) or not _fidelity_valid():
                    t0 = time.perf_counter()
                    print(f"=== [C1 Live Imprint 150/151] {arm_name} | Block {bid} | {sname} (N={n_pos}, pos={pos_list}, bs={bs}) ===", flush=True)
                    for start_i in range(0, n_pos, bs):
                        chunk_pos = pos_list[start_i : start_i + bs]
                        pending_pos = {k for k in chunk_pos if not _sample_done(k)}
                        if not pending_pos:
                            print(f"    chunk pos={chunk_pos} already complete (PNGs + finite losses), skipping.", flush=True)
                            continue
                        # Replay the full optimization batch to preserve its loss scaling.
                        # Publish only missing samples if a previous writer was interrupted.
                        zt = z_tgts[chunk_pos]
                        z0 = torch.nn.Parameter(pil_to_z0_fp32([covers_list[k] for k in chunk_pos]).clone())
                        opt = torch.optim.Adam([z0], lr=0.01)
                        t_ch = time.perf_counter()
                        l150_chunk, l151_chunk = {}, {}
                        for step in range(151):
                            opt.zero_grad()
                            z_inv = diff_invert_50(z0)
                            loss_t = ((z_inv - zt) ** 2).mean()
                            loss_t.backward()
                            opt.step()
                            if step in (0, 49, 99, 149):
                                print(
                                    f"    chunk pos={chunk_pos} step {step+1:3d}/151 | loss={float(loss_t.detach().item()):.5f} | {time.perf_counter()-t_ch:.1f}s",
                                    flush=True,
                                )
                            if step == 149:
                                p150 = z0_to_pils(z0)
                                with torch.no_grad():
                                    zc = diff_invert_50(z0.detach())
                                    l_per = ((zc - zt) ** 2).mean(dim=(1, 2, 3)).cpu().tolist()
                                for j, k in enumerate(chunk_pos):
                                    if k not in pending_pos:
                                        continue
                                    tmp_png = sdir / f".{k:02d}_s150.{os.getpid()}.png"
                                    p150[j].save(tmp_png)
                                    os.replace(tmp_png, sdir / f"{k:02d}_s150.png")
                                    l150_chunk[k] = float(l_per[j])
                            elif step == 150:
                                p151 = z0_to_pils(z0)
                                with torch.no_grad():
                                    zc = diff_invert_50(z0.detach())
                                    l_per = ((zc - zt) ** 2).mean(dim=(1, 2, 3)).cpu().tolist()
                                for j, k in enumerate(chunk_pos):
                                    if k not in pending_pos:
                                        continue
                                    tmp_png = sdir / f".{k:02d}_s151.{os.getpid()}.png"
                                    p151[j].save(tmp_png)
                                    os.replace(tmp_png, sdir / f"{k:02d}_s151.png")
                                    l151_chunk[k] = float(l_per[j])
                                    # Publish completion atomically AFTER both PNGs exist!
                                    atomic_write_json(sdir / f"{k:02d}_loss.json", {
                                        "pos": k,
                                        "source_uid": meta_rows[k]["source_uid"],
                                        "sha256_s150": sha256_file(sdir / f"{k:02d}_s150.png"),
                                        "sha256_s151": sha256_file(sdir / f"{k:02d}_s151.png"),
                                        "post_loss_s150": l150_chunk[k],
                                        "post_loss_s151": l151_chunk[k],
                                    })

                    # Compute exact cover fidelity (PSNR & LPIPS) on reopened saved PNGs + atomic loss JSONs
                    p150_re = [Image.open(sdir / f"{k:02d}_s150.png").convert("RGB") for k in pos_list]
                    p151_re = [Image.open(sdir / f"{k:02d}_s151.png").convert("RGB") for k in pos_list]
                    cov_sub = [covers_list[k] for k in pos_list]
                    lp150 = ms.lpips_pair(p150_re, cov_sub)
                    lp151 = ms.lpips_pair(p151_re, cov_sub)
                    fid_rows = []
                    for local_j, k in enumerate(pos_list):
                        loss_rec = json.loads((sdir / f"{k:02d}_loss.json").read_text(encoding="utf-8"))
                        a0 = np.asarray(cov_sub[local_j], dtype=np.float32) / 255.0
                        a150 = np.asarray(p150_re[local_j], dtype=np.float32) / 255.0
                        a151 = np.asarray(p151_re[local_j], dtype=np.float32) / 255.0
                        m150 = float(np.mean((a150 - a0) ** 2))
                        m151 = float(np.mean((a151 - a0) ** 2))
                        fid_rows.append({
                            "pos": k,
                            "source_uid": meta_rows[k]["source_uid"],
                            "dataset": meta_rows[k]["dataset"],
                            "sha256_s150": sha256_file(sdir / f"{k:02d}_s150.png"),
                            "sha256_s151": sha256_file(sdir / f"{k:02d}_s151.png"),
                            "psnr_s150": 100.0 if m150 < 1e-12 else float(-10.0 * np.log10(m150)),
                            "psnr_s151": 100.0 if m151 < 1e-12 else float(-10.0 * np.log10(m151)),
                            "lpips_s150": lp150[local_j],
                            "lpips_s151": lp151[local_j],
                            "post_loss_s150": float(loss_rec["post_loss_s150"]),
                            "post_loss_s151": float(loss_rec["post_loss_s151"]),
                        })
                    atomic_write_json(p_meta_s, {
                        "arm": arm_name,
                        "block_id": bid,
                        "stratum": sname,
                        "pos_list": pos_list,
                        "n_samples": n_pos,
                        "provenance": base_prov,
                        "elapsed_sec": time.perf_counter() - t0,
                        "psnr_s150_mean": float(np.mean([r["psnr_s150"] for r in fid_rows])),
                        "lpips_s150_mean": float(np.mean(lp150)),
                        "post_loss_s150_mean": float(np.mean([r["post_loss_s150"] for r in fid_rows])),
                        "rows": fid_rows,
                    })

                # Verify BOTH 150-update & 151-update reopened PNGs through ONE unified blind verifier!
                for tag in ("s150", "s151"):
                    cname = f"{sname}_{tag}"
                    p_pl = imp_dir / f"{cname}__plain_ddim50.json"
                    p_va = imp_dir / f"{cname}__vae100_ddim50.json"
                    do_va = spec["run_vae100"] and (tag == "s150" or verify_vae151)
                    # Recompute CURRENT on-disk PNG hashes (never trust stale stored digests!)
                    img_digests_sha = sha256_bytes(
                        "|".join(sha256_file(sdir / f"{k:02d}_{tag}.png") for k in pos_list).encode()
                    )
                    prov_tag = dict(base_prov, images_sha256=img_digests_sha)
                    need_pl = not _valid_ckpt(p_pl, n_pos, prov_tag)
                    need_va = do_va and not _valid_ckpt(p_va, n_pos, prov_tag)
                    if not need_pl and not need_va:
                        continue
                    pils_re = [Image.open(sdir / f"{k:02d}_{tag}.png").convert("RGB") for k in pos_list]
                    q_embs = ms.encode_sscd(pils_re)
                    q_bits = ms.encode_dinov2_128(pils_re) if hmode == "dinov2_128" else None
                    if need_pl:
                        z_pl = ms.invert_plain_ddim(pils_re, bs=10)
                        res = eval_block_condition(
                            arm_name, bid, cname, "plain_ddim50", z_pl, q_embs, q_bits,
                            gspp, ch, Q_proj, p_j_appD, reg_db, th_p_pl, th_s_pl, th_r_pl, prep, rel_feats, meta_rows,
                            pos_list=pos_list, provenance_digests=prov_tag,
                        )
                        atomic_write_json(p_pl, res)
                    if need_va:
                        unet_bf16.cpu(); ms.vae_fp32.cpu(); torch.cuda.empty_cache()
                        z_va, _ = ms.invert_vae100_ddim(pils_re, bs=2)
                        unet_bf16.cuda(); ms.vae_fp32.cuda()
                        res_v = eval_block_condition(
                            arm_name, bid, cname, "vae100_ddim50", z_va, q_embs, q_bits,
                            gspp, ch, Q_proj, p_j_appD, reg_db, th_p_va, th_s_va, th_r_va, prep, rel_feats, meta_rows,
                            pos_list=pos_list, provenance_digests=prov_tag,
                        )
                        atomic_write_json(p_va, res_v)
                    print(f"  Verified {arm_name} | Block {bid} | {cname} (N={n_pos}, plain={need_pl}, vae100={need_va})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[2, 3, 5, 7])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("fit_tripwire_aux")
    p1.add_argument("--n-fit", type=int, default=500)
    p1.add_argument("--n-thresh", type=int, default=500)
    p2 = sub.add_parser("run_cal50")
    p2.add_argument("--overwrite-cal50", action="store_true")
    p3 = sub.add_parser("run_confirm_prep")
    p3.add_argument("--arms", type=str, default=",".join(CORE_ARMS.keys()))
    p3.add_argument("--shared-only", action="store_true", help="Single-GPU shared prep: create keys, drafts, siblings, and freeze expected_imprint_cohort.json")
    p3.add_argument("--force-nested-cohort", action="store_true", help="Freeze nested N=40 cohort for all arms")
    p4 = sub.add_parser("run_confirm_eval")
    p4.add_argument("--arms", type=str, default=",".join(CORE_ARMS.keys()))
    p5 = sub.add_parser("run_confirm_imprint")
    p5.add_argument(
        "--arms",
        type=str,
        default="adjswap_tail_1024_64,tripwire_appD_dinov2_128,dct_tail_r24_2048_128,tripwire_full_sscd_128,farswap_tail_1024_64",
    )
    p5.add_argument("--bs", type=int, default=4)
    p5.add_argument("--blocks", type=str, default="0,1,2,3,4")
    p5.add_argument("--strata", type=str, default="sibling_imprint,cross_imprint")
    p5.add_argument("--force-nested", action="store_true", help="Must match frozen expected_imprint_cohort.json")
    args = ap.parse_args()

    dev_str = bind_authorized_gpu(args.gpu_slot)
    print(f"[HOST={_HP['host']} GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)

    if args.cmd == "fit_tripwire_aux":
        cmd_fit_tripwire_aux(n_fit=args.n_fit, n_thresh=args.n_thresh)
    elif args.cmd == "run_cal50":
        cmd_run_cal50(overwrite=args.overwrite_cal50)
    elif args.cmd == "run_confirm_prep":
        cmd_run_confirm_prep(
            [a.strip() for a in args.arms.split(",") if a.strip()],
            shared_only=args.shared_only,
            force_nested_cohort=args.force_nested_cohort,
        )
    elif args.cmd == "run_confirm_eval":
        cmd_run_confirm_eval([a.strip() for a in args.arms.split(",") if a.strip()])
    elif args.cmd == "run_confirm_imprint":
        cmd_run_confirm_imprint(
            [a.strip() for a in args.arms.split(",") if a.strip()],
            bs=args.bs,
            blocks=[int(x) for x in args.blocks.split(",") if x.strip()],
            strata=[s.strip() for s in args.strata.split(",") if s.strip()],
            force_nested=args.force_nested,
        )
