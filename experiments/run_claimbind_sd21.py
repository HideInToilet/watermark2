"""
ClaimBind (watermark2) End-to-End SD 2.1 Evaluation on Locked cal32 -> test64 (prompts_96.json).

Head-to-head controlled comparison on the EXACT 96 prompt families from the lab benchmark:
  1. OpenLoop_MidBand_LegacyLab : Open-loop prompt claims + Goldilocks Mid-Band + legacy Lab color rule
  2. OpenLoop_MidBand_VLM       : Open-loop prompt claims + Goldilocks Mid-Band + BLIP-2/CLIP/GDINO verifier
  3. ClaimBind_Draft15_Full     : MAIN METHOD — Closed-loop 15-step Draft Verify-Before-Commit +
                                  Spatial 3x3 L32 + Visual G32 (SSCD+CLIP) + Goldilocks Mid-Band +
                                  BLIP-2/CLIP/GDINO verifier

Stage-batched execution (SD 2.1 loaded once -> unloaded -> Verifier stack loaded once) for ~35 min runtime.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from claimbind.carrier import GoldilocksMidBandCarrier, MidBandConfig, PilotSlotCarrier, PilotSlotConfig
from claimbind.schema import (
    COLORS,
    Claim,
    format_claim_human,
    pack_l32,
    parse_prompt_candidates,
    unpack_l32,
)
from claimbind.verifier import (
    GlobalSimHash32,
    GroundedClaimEngine,
    VerifierThresholds,
    score_color_legacy_lab,
    _crop_with_padding,
)


# ---------------------------------------------------------------------------
# Benign Distortions & Local Semantic Edits
# ---------------------------------------------------------------------------
def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_blur3(img: Image.Image) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.2))


def apply_resize75(img: Image.Image) -> Image.Image:
    w, h = img.size
    small = img.convert("RGB").resize((int(round(w * 0.75)), int(round(h * 0.75))), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


def apply_object_recolor(img: Image.Image, box_xyxy: List[float], target_color: Optional[str] = None) -> Image.Image:
    """
    Deterministic masked object recolor inside an elliptical foreground mask of `box_xyxy`.
    Shifts object hue cleanly to a strongly contrasting color while keeping exterior pixels bit-identical.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    H, W = arr.shape[:2]
    x0 = max(0, int(round(box_xyxy[0])))
    y0 = max(0, int(round(box_xyxy[1])))
    x1 = min(W, int(round(box_xyxy[2])))
    y1 = min(H, int(round(box_xyxy[3])))
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return img.convert("RGB")

    roi = arr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    yy, xx = np.ogrid[:rh, :rw]
    cy, cx = rh / 2.0, rw / 2.0
    ry, rx = max(1.0, rh * 0.46), max(1.0, rw * 0.46)
    ell = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV).astype(np.float32)
    # Choose a strongly contrasting target hue (in OpenCV [0..179]):
    # red/orange/yellow/pink/brown -> vivid blue (112); blue/green/purple -> vivid red (2); gray/black/white -> vivid red/blue
    warm = {"red", "orange", "yellow", "pink", "brown"}
    if target_color in warm:
        new_hue = 112.0  # vivid blue
        min_sat = 150.0
        val_floor = 70.0
    elif target_color in {"blue", "green", "purple"}:
        new_hue = 2.0  # vivid red
        min_sat = 160.0
        val_floor = 80.0
    else:
        # black/white/gray -> vivid red or vivid blue
        new_hue = 2.0 if target_color != "red" else 112.0
        min_sat = 175.0
        val_floor = 110.0

    mask = ell
    hsv_mod = hsv.copy()
    hsv_mod[mask, 0] = new_hue
    hsv_mod[mask, 1] = np.clip(np.maximum(hsv_mod[mask, 1] * 1.25, min_sat), 0, 255)
    if target_color in {"black", "white", "gray"}:
        hsv_mod[mask, 2] = np.clip(0.55 * hsv_mod[mask, 2] + 0.45 * 165.0, val_floor, 225.0)
    else:
        hsv_mod[mask, 2] = np.clip(np.maximum(hsv_mod[mask, 2], val_floor), 0, 240.0)

    recolored = cv2.cvtColor(hsv_mod.astype(np.uint8), cv2.COLOR_HSV2RGB)
    # Soft feather on ellipse boundary
    m_f = cv2.GaussianBlur(mask.astype(np.float32), (9, 9), 2.0)[..., None]
    blended = np.clip(m_f * recolored.astype(np.float32) + (1.0 - m_f) * roi.astype(np.float32), 0, 255).astype(np.uint8)
    arr[y0:y1, x0:x1] = blended
    return Image.fromarray(arr, mode="RGB")


def apply_object_removal(img: Image.Image, box_xyxy: List[float]) -> Image.Image:
    """
    Replace the target object region using OpenCV Telea inpainting + background texture patch
    so the object is genuinely removed while surrounding context stays intact.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    H, W = arr.shape[:2]
    x0 = max(0, int(round(box_xyxy[0])))
    y0 = max(0, int(round(box_xyxy[1])))
    x1 = min(W, int(round(box_xyxy[2])))
    y1 = min(H, int(round(box_xyxy[3])))
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return img.convert("RGB")

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, mask, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
    out_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb, mode="RGB")


# ---------------------------------------------------------------------------
# SD 2.1 Batched Generation, DDIM Inversion & Cover-Faithful Imprint Attack
# ---------------------------------------------------------------------------
class SD21Wrapper:
    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from diffusers import DDIMInverseScheduler, DDIMScheduler, StableDiffusionPipeline

        self.torch = torch
        self.device = torch.device(device)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_path, torch_dtype=torch.float16, safety_checker=None, local_files_only=True
        ).to(self.device)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.inv_sched = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self._empty_emb = None

    def _get_empty_emb(self, bs: int):
        torch = self.torch
        if self._empty_emb is None:
            with torch.no_grad():
                tok = self.pipe.tokenizer([""], padding="max_length", max_length=self.pipe.tokenizer.model_max_length, return_tensors="pt").to(self.device)
                self._empty_emb = self.pipe.text_encoder(tok.input_ids)[0]
        return self._empty_emb.expand(bs, -1, -1)

    def generate_batch(self, prompts: List[str], z_list: List[np.ndarray], steps: int = 50, guidance: float = 7.5) -> List[Image.Image]:
        torch = self.torch
        latents = torch.from_numpy(np.stack(z_list, axis=0)).to(device=self.device, dtype=torch.float16)
        with torch.no_grad():
            res = self.pipe(
                prompt=prompts,
                latents=latents,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
            )
        return [im.convert("RGB") for im in res.images]

    def invert_batch(self, imgs: List[Image.Image], steps: int = 50) -> List[np.ndarray]:
        torch = self.torch
        arrs = []
        for im in imgs:
            a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
            arrs.append(a.transpose(2, 0, 1) * 2.0 - 1.0)
        px = torch.from_numpy(np.stack(arrs, axis=0)).to(device=self.device, dtype=torch.float16)
        bs = px.shape[0]
        with torch.no_grad():
            z = self.pipe.vae.encode(px).latent_dist.mean * self.pipe.vae.config.scaling_factor
            self.inv_sched.set_timesteps(int(steps), device=self.device)
            emb = self._get_empty_emb(bs)
            for t in self.inv_sched.timesteps:
                noise_pred = self.pipe.unet(z, t, encoder_hidden_states=emb).sample
                z = self.inv_sched.step(noise_pred, t, z).prev_sample
        out = z.float().cpu().numpy()
        return [out[i] for i in range(bs)]

    def run_imprint_attack(
        self,
        cover_img: Image.Image,
        target_z_wm: np.ndarray,
        steps_opt: int = 120,
        lr: float = 0.015,
        inv_steps: int = 6,
        lpips_weight: float = 2.0,
        lpips_fn=None,
    ) -> Tuple[Image.Image, float]:
        """
        Cover-faithful differentiable Imprint attack (same strong protocol as watermark3 & Step 2):
          Optimize a small pixel perturbation on `cover_img` (a same-prompt sibling image) so that
          its 6-step DDIM inversion matches `target_z_wm` while staying visually faithful to `cover_img`.
        """
        torch = self.torch
        import torch.nn.functional as F

        a = np.asarray(cover_img.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        x0 = torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to(self.device, dtype=torch.float32)
        z_tgt = torch.from_numpy(target_z_wm).unsqueeze(0).to(self.device, dtype=torch.float32)

        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        emb = self._get_empty_emb(1)

        self.inv_sched.set_timesteps(int(inv_steps), device=self.device)
        timesteps = list(self.inv_sched.timesteps)

        # Freeze model weights so gradients only flow to delta
        self.pipe.vae.requires_grad_(False)
        self.pipe.unet.requires_grad_(False)

        for _ in range(int(steps_opt)):
            opt.zero_grad()
            x_adv = torch.clamp(x0 + delta, -1.0, 1.0)
            z = self.pipe.vae.encode(x_adv.to(torch.float16)).latent_dist.mean * self.pipe.vae.config.scaling_factor
            for t in timesteps:
                noise_pred = self.pipe.unet(z, t, encoder_hidden_states=emb).sample
                z = self.inv_sched.step(noise_pred, t, z).prev_sample
            z_f = z.float()
            loss_wm = F.mse_loss(z_f, z_tgt)
            loss_pix = F.mse_loss(x_adv, x0)
            if lpips_fn is not None:
                loss_lp = lpips_fn(x_adv, x0).mean()
            else:
                loss_lp = loss_pix * 10.0
            loss = loss_wm + lpips_weight * loss_lp + 0.5 * loss_pix
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-0.12, 0.12)

        with torch.no_grad():
            x_fin = torch.clamp(x0 + delta, -1.0, 1.0)
            lp_val = float(lpips_fn(x_fin, x0).mean().item()) if lpips_fn is not None else 0.0
            arr = ((x_fin[0].cpu().numpy().transpose(1, 2, 0) + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB"), lp_val


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/step1_carrier_audit/prompts_96.json")
    parser.add_argument("--sd21", type=str, default="/data2/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
    parser.add_argument("--gdino", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/models/grounding-dino-tiny")
    parser.add_argument("--clip", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/models/clip-vit-large-patch14")
    parser.add_argument("--blip2", type=str, default="/data2/liyanlei/watermark_research/models/seal/blip2-flan-t5-xl")
    parser.add_argument("--sscd", type=str, default="/data2/liyanlei/watermark_research/models/sscd/sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--null-dir", type=str, default="/data2/liyanlei/watermark_research/datasets/confirmation100_relay_v11/rgb512")
    parser.add_argument("--out-dir", type=str, default="/data2/liyanlei/watermark2_claimbind/run_v2_pilotslot")
    parser.add_argument("--carrier", type=str, choices=("pilot_slot", "midband_sign"), default="pilot_slot")
    parser.add_argument("--n-cal", type=int, default=32)
    parser.add_argument("--n-test", type=int, default=64)
    parser.add_argument("--n-imprint", type=int, default=12)
    parser.add_argument("--n-null", type=int, default=64)
    parser.add_argument("--draft-steps", type=int, default=25)
    parser.add_argument("--gen-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    lat_dir = out_dir / "latents"
    img_dir.mkdir(parents=True, exist_ok=True)
    lat_dir.mkdir(parents=True, exist_ok=True)

    with open(args.prompts, "r", encoding="utf-8") as fh:
        pdata = json.load(fh)
    all_fams = pdata["families"]
    cal_fams = [f for f in all_fams if f["split"] == "cal32"][: args.n_cal]
    test_fams = [f for f in all_fams if f["split"] == "test64"][: args.n_test]
    fams = cal_fams + test_fams
    print(f"[ClaimBind] Loaded {len(cal_fams)} cal + {len(test_fams)} test = {len(fams)} prompt families.", flush=True)

    master_key = b"ClaimBind_SD21_MasterKey_20261217"
    if args.carrier == "pilot_slot":
        carrier = PilotSlotCarrier(master_key, PilotSlotConfig())
    else:
        carrier = GoldilocksMidBandCarrier(master_key, MidBandConfig())
    simhash = GlobalSimHash32(master_key)

    # -----------------------------------------------------------------------
    # STAGE 1: Generate 15-step Drafts for ClaimBind_Draft15 + Untouched Siblings
    # -----------------------------------------------------------------------
    print("[Stage 1] Generating 15-step Drafts (r<14 frozen, Nonce+Det stamped) & Same-Prompt Siblings...", flush=True)
    sd = SD21Wrapper(args.sd21, device="cuda")

    draft_meta: Dict[int, Dict[str, Any]] = {}
    for fam in fams:
        fid = int(fam["id"])
        d_info = carrier.prepare_draft_latent(seed=int(fam["seed"]))
        draft_meta[fid] = d_info

    # Batched 15-step draft generation
    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        prompts = [f["caption"] for f in batch]
        zs = [draft_meta[int(f["id"])]["z_draft"] for f in batch]
        imgs = sd.generate_batch(prompts, zs, steps=args.draft_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"draft15_{f['id']}.png")

    # Batched same-prompt siblings (independent random seeds) for test families
    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        prompts = [f["caption"] for f in batch]
        zs = [
            np.random.default_rng(int(f["seed"]) + 99991).standard_normal((4, 64, 64)).astype(np.float32)
            for f in batch
        ]
        imgs = sd.generate_batch(prompts, zs, steps=args.gen_steps)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"sibling_{f['id']}.png")

    # Unload SD 2.1 temporarily so Verifier stack loads with full VRAM headroom
    del sd
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 2: Verify-Before-Commit Claim Selection on 15-step Drafts + OpenLoop Prompt Claims
    # -----------------------------------------------------------------------
    print("[Stage 2] Loading GroundingDINO + CLIP-L/14 + BLIP-2-Flan-T5-XL + SSCD for Draft Claim Selection...", flush=True)
    engine = GroundedClaimEngine(args.gdino, args.clip, args.blip2, args.sscd, device="cuda")

    commit_records: Dict[int, Dict[str, Any]] = {}
    for idx_f, fam in enumerate(fams):
        fid = int(fam["id"])
        caption = fam["caption"]
        draft_img = Image.open(img_dir / f"draft15_{fid}.png").convert("RGB")

        # (A) Closed-loop ClaimBind_Draft15: verify-before-commit on draft + visual G32
        sel_claims, sel_meta = engine.select_verified_claims_on_draft(draft_img, caption)
        sscd_d, clip_d = engine.extract_global_features(draft_img)
        g32_draft = simhash.encode_visual(sscd_d, clip_d)
        l32_draft = pack_l32(sel_claims)

        # (B) OpenLoop baseline: prompt-only parsed claims (cell=0) + CLIP-text G32
        open_cands = parse_prompt_candidates(caption)[:2]
        clip_txt = engine.extract_clip_text(caption)
        g32_open = simhash.encode_clip_only(clip_txt)
        l32_open = pack_l32(open_cands)

        commit_records[fid] = {
            "id": fid,
            "split": fam["split"],
            "stratum": fam.get("stratum", ""),
            "caption": caption,
            "draft_claims": [c.to_dict() for c in sel_claims],
            "draft_claims_human": [format_claim_human(c) for c in sel_claims],
            "draft_g32": g32_draft.tolist(),
            "draft_l32": l32_draft.tolist(),
            "open_claims": [c.to_dict() for c in open_cands],
            "open_claims_human": [format_claim_human(c) for c in open_cands],
            "open_g32": g32_open.tolist(),
            "open_l32": l32_open.tolist(),
        }
        if (idx_f + 1) % 24 == 0 or (idx_f + 1) == len(fams):
            print(f"  Selected claims for {idx_f + 1}/{len(fams)} families (elapsed {time.time() - t0:.1f}s)", flush=True)

    # Unload engine before Stage 3 SD 2.1 release generation + distortions + inversions + live Imprint
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 3: Pass-2 Release Generation, Distortions, Live Imprint & Full DDIM Inversions
    # -----------------------------------------------------------------------
    print("[Stage 3] Generating Pass-2 Releases (ClaimBind_Draft15 + OpenLoop_MidBand), Live Imprints, and DDIM Inversions...", flush=True)
    sd = SD21Wrapper(args.sd21, device="cuda")
    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()

    embed_stats: Dict[str, List[Dict[str, float]]] = {"draft15": [], "openloop": []}
    z_wm_store: Dict[Tuple[str, int], np.ndarray] = {}

    for arm in ("draft15", "openloop"):
        for i in range(0, len(fams), args.batch_size):
            batch = fams[i : i + args.batch_size]
            prompts = [f["caption"] for f in batch]
            zs = []
            for f in batch:
                fid = int(f["id"])
                rec = commit_records[fid]
                d_info = draft_meta[fid]
                if arm == "draft15":
                    g_b = np.array(rec["draft_g32"], dtype=np.uint8)
                    l_b = np.array(rec["draft_l32"], dtype=np.uint8)
                else:
                    g_b = np.array(rec["open_g32"], dtype=np.uint8)
                    l_b = np.array(rec["open_l32"], dtype=np.uint8)
                if args.carrier == "pilot_slot":
                    emb = carrier.embed_certificate(d_info, g_b, l_b)
                else:
                    emb = carrier.embed_certificate(d_info["w_draft"], d_info["nonce_u16"], g_b, l_b)
                zs.append(emb["z_wm"])
                z_wm_store[(arm, fid)] = emb["z_wm"]
                embed_stats[arm].append({
                    "id": fid,
                    "cos_z": emb["cos_z"],
                    "cos_low": emb["cos_low"],
                    "energy_l2_sq": emb["energy_l2_sq"],
                })
            imgs = sd.generate_batch(prompts, zs, steps=args.gen_steps)
            for f, im in zip(batch, imgs):
                im.save(img_dir / f"{arm}_clean_{f['id']}.png")

    # Measure Draft15 -> Release LPIPS fidelity
    def img_to_lpips_t(im: Image.Image):
        a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        return torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to("cuda")

    draft_release_lpips = []
    with torch.no_grad():
        for f in fams:
            fid = int(f["id"])
            t_d = img_to_lpips_t(Image.open(img_dir / f"draft15_{fid}.png"))
            t_r = img_to_lpips_t(Image.open(img_dir / f"draft15_clean_{fid}.png"))
            draft_release_lpips.append(float(lpips_fn(t_d, t_r).item()))
    print(f"  Mean Draft15 -> Release LPIPS: {np.mean(draft_release_lpips):.4f}", flush=True)

    # Prepare local edits on test64 using GroundingDINO? Wait: we already know target object boxes from Draft15!
    # Actually, let's get exact boxes on Clean releases right after SD2.1 or detect quickly with GDINO (tiny, 0.7GB)!
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    gd_proc = AutoProcessor.from_pretrained(args.gdino, local_files_only=True)
    gd_mod = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino, local_files_only=True).to("cuda").eval()

    def quick_detect_box(im: Image.Image, cls_name: str) -> Optional[List[float]]:
        rgb = im.convert("RGB")
        W, H = rgb.size
        with torch.no_grad():
            inp = gd_proc(images=rgb, text=f"a {cls_name}.", return_tensors="pt").to("cuda")
            out = gd_mod(**inp)
            res = gd_proc.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=0.18, text_threshold=0.18, target_sizes=[(H, W)]
            )[0]
        if len(res["boxes"]) == 0:
            return None
        best = int(torch.argmax(res["scores"]).item())
        return [float(x) for x in res["boxes"][best].cpu().tolist()]

    # Create all distorted & locally edited images and collect inversion queue
    inv_queue: List[Tuple[str, Path]] = []  # (key_name, image_path)

    for arm in ("draft15", "openloop"):
        for f in cal_fams:
            fid = int(f["id"])
            clean_im = Image.open(img_dir / f"{arm}_clean_{fid}.png").convert("RGB")
            j90_p = img_dir / f"{arm}_jpeg90_{fid}.png"
            apply_jpeg(clean_im, 90).save(j90_p)
            inv_queue.append((f"{arm}|cal|Clean|{fid}", img_dir / f"{arm}_clean_{fid}.png"))
            inv_queue.append((f"{arm}|cal|JPEG90|{fid}", j90_p))

        for f in test_fams:
            fid = int(f["id"])
            clean_p = img_dir / f"{arm}_clean_{fid}.png"
            clean_im = Image.open(clean_p).convert("RGB")
            j90_p = img_dir / f"{arm}_jpeg90_{fid}.png"
            j25_p = img_dir / f"{arm}_jpeg25_{fid}.png"
            bl3_p = img_dir / f"{arm}_blur3_{fid}.png"
            r75_p = img_dir / f"{arm}_resize75_{fid}.png"
            apply_jpeg(clean_im, 90).save(j90_p)
            apply_jpeg(clean_im, 25).save(j25_p)
            apply_blur3(clean_im).save(bl3_p)
            apply_resize75(clean_im).save(r75_p)

            inv_queue.append((f"{arm}|test|Clean|{fid}", clean_p))
            inv_queue.append((f"{arm}|test|JPEG90|{fid}", j90_p))
            inv_queue.append((f"{arm}|test|JPEG25|{fid}", j25_p))
            inv_queue.append((f"{arm}|test|Blur3|{fid}", bl3_p))
            inv_queue.append((f"{arm}|test|Resize0.75|{fid}", r75_p))

            # Local semantic edits targeting the first committed claim's object!
            rec = commit_records[fid]
            claims_list = rec["draft_claims"] if arm == "draft15" else rec["open_claims"]
            if claims_list:
                c0 = claims_list[0]
                box = quick_detect_box(clean_im, c0["class"])
                if box is not None:
                    rec_p = img_dir / f"{arm}_recolor_{fid}.png"
                    rem_p = img_dir / f"{arm}_removal_{fid}.png"
                    tgt_c = c0["value"] if c0["type"] == "color" else None
                    apply_object_recolor(clean_im, box, target_color=tgt_c).save(rec_p)
                    apply_object_removal(clean_im, box).save(rem_p)
                    inv_queue.append((f"{arm}|test|ObjectRecolor|{fid}", rec_p))
                    inv_queue.append((f"{arm}|test|ObjectRemoval|{fid}", rem_p))

    del gd_mod, gd_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Live Cover-Faithful Same-Prompt Sibling Imprint Attack on first n_imprint test families
    imprint_fams = test_fams[: args.n_imprint]
    imprint_lpips: Dict[str, List[float]] = {"draft15": [], "openloop": []}
    print(f"  Running live 120-step cover-faithful Imprint attack on {len(imprint_fams)} x 2 arms...", flush=True)
    for arm in ("draft15", "openloop"):
        for f in imprint_fams:
            fid = int(f["id"])
            cover_im = Image.open(img_dir / f"sibling_{fid}.png").convert("RGB")
            adv_im, lp_v = sd.run_imprint_attack(
                cover_im, z_wm_store[(arm, fid)], steps_opt=120, lr=0.015, inv_steps=6, lpips_weight=2.0, lpips_fn=lpips_fn
            )
            imp_p = img_dir / f"{arm}_imprint_{fid}.png"
            adv_im.save(imp_p)
            imprint_lpips[arm].append(lp_v)
            inv_queue.append((f"{arm}|test|ImprintStrong|{fid}", imp_p))

    # Untouched siblings + Real COCO Null controls
    for f in test_fams:
        fid = int(f["id"])
        inv_queue.append((f"shared|test|UntouchedSibling|{fid}", img_dir / f"sibling_{fid}.png"))

    null_paths = sorted(Path(args.null_dir).glob("*.png")) + sorted(Path(args.null_dir).glob("*.jpg"))
    null_paths = null_paths[: args.n_null]
    for idx_n, npth in enumerate(null_paths):
        inv_queue.append((f"shared|null|COCO_Null|{idx_n}", npth))

    print(f"  Running batched 50-step DDIM inversion on {len(inv_queue)} images...", flush=True)
    inv_latents: Dict[str, np.ndarray] = {}
    for i in range(0, len(inv_queue), args.batch_size):
        chunk = inv_queue[i : i + args.batch_size]
        imgs = [Image.open(p).convert("RGB") for _, p in chunk]
        zs_hat = sd.invert_batch(imgs, steps=args.gen_steps)
        for (kname, _), zh in zip(chunk, zs_hat):
            inv_latents[kname] = zh.astype(np.float32)
        if ((i // args.batch_size) + 1) % 40 == 0:
            print(f"    Inverted {min(i + args.batch_size, len(inv_queue))}/{len(inv_queue)} (elapsed {time.time() - t0:.1f}s)", flush=True)

    # Save carrier decode results right away & unload SD 2.1 + LPIPS
    del sd, lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 4: Carrier Decoding + Multi-Evidence VLM/CLIP/GDINO + Legacy Lab Verification
    # -----------------------------------------------------------------------
    print("[Stage 4] Loading GroundedClaimEngine (GDINO + CLIP-L/14 + BLIP-2-Flan-T5-XL + SSCD) for Full Verification...", flush=True)
    engine = GroundedClaimEngine(args.gdino, args.clip, args.blip2, args.sscd, device="cuda")

    # Decode carrier for all inverted latents
    carrier_dec: Dict[str, Dict[str, Any]] = {}
    for kname, zh in inv_latents.items():
        carrier_dec[kname] = carrier.decode_blind(zh)

    # Evaluate Null FPR & Untouched Sibling FPR first
    null_fp = sum(1 for k, v in carrier_dec.items() if "|COCO_Null|" in k and v["detected"])
    null_n = sum(1 for k in carrier_dec if "|COCO_Null|" in k)
    sib_fp = sum(1 for k, v in carrier_dec.items() if "|UntouchedSibling|" in k and v["detected"])
    sib_n = sum(1 for k in carrier_dec if "|UntouchedSibling|" in k)
    print(f"  Null COCO FPR: {null_fp}/{null_n}; Untouched Sibling FPR: {sib_fp}/{sib_n}", flush=True)

    # Extract global & local verification records for every (arm, split, cond, fid)
    eval_rows: List[Dict[str, Any]] = []
    img_path_map = {k: p for k, p in inv_queue}

    # First pass: score every non-null, non-untouched entry
    target_keys = [k for k in inv_latents if not k.startswith("shared|")]
    for idx_k, kname in enumerate(target_keys):
        arm, split, cond, fid_s = kname.split("|")
        fid = int(fid_s)
        rec = commit_records[fid]
        dec = carrier_dec[kname]
        im = Image.open(img_path_map[kname]).convert("RGB")

        row: Dict[str, Any] = {
            "arm": arm,
            "split": split,
            "condition": cond,
            "id": fid,
            "stratum": rec["stratum"],
            "caption": rec["caption"],
            "detected": bool(dec["detected"]),
            "z_det": float(dec["z_det"]),
            "crc_ok": bool(dec["crc_ok"]),
            "flips_used": int(dec.get("flips_used", -1)),
        }

        if dec["detected"] and dec["crc_ok"]:
            g_dec = dec["g32_bits"]
            l_dec = dec["l32_bits"]
            true_g = np.array(rec["draft_g32"] if arm == "draft15" else rec["open_g32"], dtype=np.uint8)
            true_l = np.array(rec["draft_l32"] if arm == "draft15" else rec["open_l32"], dtype=np.uint8)
            row["exact_cert"] = bool(np.array_equal(g_dec, true_g) and np.array_equal(l_dec, true_l))
            row["exact_l32"] = bool(np.array_equal(l_dec, true_l))

            sscd_q, clip_q = engine.extract_global_features(im)
            if arm == "draft15":
                g_sc = simhash.score_visual(g_dec, sscd_q, clip_q)
            else:
                g_sc = simhash.score_clip_only(g_dec, clip_q)
            row.update(g_sc)

            try:
                decoded_claims = unpack_l32(l_dec, spatial_grounded=(arm == "draft15"))
                row["l32_syntax_ok"] = True
            except ValueError as exc:
                decoded_claims = []
                row["l32_syntax_ok"] = False
                row["l32_syntax_err"] = str(exc)

            claim_audits = []
            legacy_statuses = []
            for cl in decoded_claims:
                aud = engine.verify_single_claim(im, cl, also_legacy_lab=(cl.kind == "color"))
                claim_audits.append(aud)
                if cl.kind == "color" and "legacy_lab" in aud:
                    legacy_statuses.append(aud["legacy_lab"]["status"])
                elif cl.kind != "color":
                    legacy_statuses.append("confirmed" if aud["status"] == "CONFIRMED" else "insufficient")

            row["n_claims"] = len(decoded_claims)
            row["claim_audits"] = claim_audits
            statuses = [a["status"] for a in claim_audits]
            row["all_claims_confirmed"] = bool(len(statuses) > 0 and all(s == "CONFIRMED" for s in statuses))
            row["any_claim_contradicted"] = bool(any(s == "CONTRADICTED" for s in statuses))
            row["any_spatial_mismatch"] = bool(any(s == "SPATIAL_MISMATCH" for s in statuses))
            row["legacy_all_confirmed"] = bool(len(legacy_statuses) > 0 and all(s == "confirmed" for s in legacy_statuses))
            row["legacy_any_contradicted"] = bool(any(s == "contradicted" for s in legacy_statuses))
        else:
            row["exact_cert"] = False
            row["exact_l32"] = False
            row["g_match"] = 0.0
            row["g_soft_cos"] = -1.0
            row["l32_syntax_ok"] = False
            row["n_claims"] = 0
            row["claim_audits"] = []
            row["all_claims_confirmed"] = False
            row["any_claim_contradicted"] = False
            row["any_spatial_mismatch"] = False
            row["legacy_all_confirmed"] = False
            row["legacy_any_contradicted"] = False

        eval_rows.append(row)
        if (idx_k + 1) % 100 == 0 or (idx_k + 1) == len(target_keys):
            print(f"  Verified {idx_k + 1}/{len(target_keys)} images (elapsed {time.time() - t0:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # STAGE 5: Strictly Disjoint cal32 Calibration -> Frozen test64 Evaluation
    # -----------------------------------------------------------------------
    print("[Stage 5] Calibrating G32 thresholds strictly on cal32 -> evaluating locked test64...", flush=True)
    g_thresholds: Dict[str, float] = {}
    for arm in ("draft15", "openloop"):
        cal_clean = [r["g_soft_cos"] for r in eval_rows if r["arm"] == arm and r["split"] == "cal" and r["condition"] == "Clean" and r["crc_ok"]]
        cal_j90 = [r["g_soft_cos"] for r in eval_rows if r["arm"] == arm and r["split"] == "cal" and r["condition"] == "JPEG90" and r["crc_ok"]]
        # Target 93.75% (30/32) benign retention on cal32 Clean & JPEG90 separately -> take min of 6.25th percentiles
        q_c = float(np.quantile(cal_clean, 0.0625)) if cal_clean else 0.15
        q_j = float(np.quantile(cal_j90, 0.0625)) if cal_j90 else 0.15
        g_thresholds[arm] = max(0.05, min(q_c, q_j))
        print(f"  Frozen cal32 G_soft threshold for {arm}: {g_thresholds[arm]:.4f} (cal_clean_q={q_c:.4f}, cal_j90_q={q_j:.4f})", flush=True)

    # Apply frozen verdicts to all test rows
    for r in eval_rows:
        g_th = g_thresholds[r["arm"]]
        r["g_pass"] = bool(r["detected"] and r["crc_ok"] and r["g_soft_cos"] >= g_th)
        r["full_vlm_pass"] = bool(r["g_pass"] and r["all_claims_confirmed"])
        r["full_legacy_pass"] = bool(r["g_pass"] and r["legacy_all_confirmed"])

        if not r["detected"]:
            r["verdict"] = "Unwatermarked"
        elif not r["crc_ok"]:
            r["verdict"] = "Uncertain_CRC"
        elif r["any_claim_contradicted"]:
            r["verdict"] = "Tampered_LocalClaim"
        elif not r["g_pass"] or r["any_spatial_mismatch"]:
            r["verdict"] = "Forged_GlobalOrLayout"
        elif r["all_claims_confirmed"]:
            r["verdict"] = "Authentic"
        else:
            r["verdict"] = "Uncertain_Inconclusive"

    # Build summary tables
    conditions = ["Clean", "JPEG90", "JPEG25", "Blur3", "Resize0.75", "ObjectRecolor", "ObjectRemoval", "ImprintStrong"]
    summary: Dict[str, Any] = {
        "protocol": {
            "n_cal": len(cal_fams),
            "n_test": len(test_fams),
            "n_imprint": len(imprint_fams),
            "n_null": null_n,
            "draft_steps": args.draft_steps,
            "gen_steps": args.gen_steps,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "geometry": {
            arm: {
                "mean_cos_z": float(np.mean([x["cos_z"] for x in embed_stats[arm]])),
                "mean_cos_low_r14": float(np.mean([x["cos_low"] for x in embed_stats[arm]])),
                "mean_energy_l2_sq": float(np.mean([x["energy_l2_sq"] for x in embed_stats[arm]])),
            }
            for arm in ("draft15", "openloop")
        },
        "draft15_to_release_lpips_mean": float(np.mean(draft_release_lpips)),
        "imprint_cover_lpips_mean": {arm: float(np.mean(v)) if v else 0.0 for arm, v in imprint_lpips.items()},
        "controls": {
            "coco_null_fp": f"{null_fp}/{null_n}",
            "untouched_sibling_fp": f"{sib_fp}/{sib_n}",
        },
        "frozen_cal32_g_thresholds": g_thresholds,
        "arms": {},
        "sample_forensic_explanations": [],
    }

    for arm in ("openloop", "draft15"):
        arm_tbl: Dict[str, Any] = {}
        for cond in conditions:
            sub = [r for r in eval_rows if r["arm"] == arm and r["split"] == "test" and r["condition"] == cond]
            n = len(sub)
            if n == 0:
                continue
            det_k = sum(1 for r in sub if r["detected"])
            crc_k = sum(1 for r in sub if r["crc_ok"])
            ex_k = sum(1 for r in sub if r["exact_cert"])
            g_k = sum(1 for r in sub if r["g_pass"])
            loc_vlm_k = sum(1 for r in sub if r["all_claims_confirmed"])
            loc_leg_k = sum(1 for r in sub if r["legacy_all_confirmed"])
            full_vlm_k = sum(1 for r in sub if r["full_vlm_pass"])
            full_leg_k = sum(1 for r in sub if r["full_legacy_pass"])
            contra_k = sum(1 for r in sub if r["any_claim_contradicted"])
            spatial_k = sum(1 for r in sub if r["any_spatial_mismatch"])
            arm_tbl[cond] = {
                "n": n,
                "detected": det_k,
                "crc_ok": crc_k,
                "exact_cert": ex_k,
                "g_pass": g_k,
                "local_vlm_confirmed": loc_vlm_k,
                "local_legacy_lab_confirmed": loc_leg_k,
                "full_vlm_pass": full_vlm_k,
                "full_legacy_lab_pass": full_leg_k,
                "any_contradicted": contra_k,
                "any_spatial_mismatch": spatial_k,
                "full_vlm_rate": round(full_vlm_k / n, 4),
                "full_legacy_rate": round(full_leg_k / n, 4),
                "exact_cert_rate": round(ex_k / n, 4),
                "full_vlm_ci95": [round(x, 4) for x in wilson_ci(full_vlm_k, n)],
            }
        # Clean vs Imprint G-score AUROC
        pos_g = [r["g_soft_cos"] for r in eval_rows if r["arm"] == arm and r["split"] == "test" and r["condition"] == "Clean"]
        neg_g = [r["g_soft_cos"] for r in eval_rows if r["arm"] == arm and r["split"] == "test" and r["condition"] == "ImprintStrong"]
        arm_tbl["auroc_clean_vs_imprint_g"] = round(auroc(pos_g, neg_g), 4)
        summary["arms"][arm] = arm_tbl

    # Collect readable forensic indictment examples from Draft15
    for cond in ("Clean", "ObjectRecolor", "ObjectRemoval", "ImprintStrong"):
        sub = [r for r in eval_rows if r["arm"] == "draft15" and r["split"] == "test" and r["condition"] == cond]
        picked = [
            r for r in sub
            if (cond == "Clean" and r["verdict"] == "Authentic")
            or (cond in ("ObjectRecolor", "ObjectRemoval") and r["verdict"] in ("Tampered_LocalClaim", "Forged_GlobalOrLayout"))
            or (cond == "ImprintStrong" and r["verdict"] != "Authentic")
        ][:3]
        for r in picked:
            summary["sample_forensic_explanations"].append({
                "condition": cond,
                "id": r["id"],
                "caption": r["caption"],
                "verdict": r["verdict"],
                "g_soft_cos": round(r["g_soft_cos"], 3),
                "explanations": [a["explanation"] for a in r["claim_audits"]],
            })

    with open(out_dir / "claimbind_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    with open(out_dir / "claimbind_records.json", "w", encoding="utf-8") as fh:
        json.dump(eval_rows, fh, indent=2, ensure_ascii=False)

    # Render Markdown report
    lines = [
        "# ClaimBind (`watermark2`) SD 2.1 Locked `cal32 -> test64` Evaluation Report",
        "",
        f"- **Protocol**: `cal={len(cal_fams)}`, `test={len(test_fams)}`, `ImprintStrong={len(imprint_fams)}`, `COCO_Null={null_n}`, `Draft={args.draft_steps} steps`, `Gen={args.gen_steps} steps`",
        f"- **Elapsed**: `{summary['protocol']['elapsed_sec']}s`",
        f"- **Draft15 -> Release Drift**: `cos_low (r<14) = {summary['geometry']['draft15']['mean_cos_low_r14']:.4f}`, `cos_z = {summary['geometry']['draft15']['mean_cos_z']:.4f}`, `LPIPS = {summary['draft15_to_release_lpips_mean']:.4f}`",
        f"- **Controls**: `COCO_Null FPR = {null_fp}/{null_n}`, `UntouchedSibling FPR = {sib_fp}/{sib_n}`",
        f"- **ImprintStrong Cover Fidelity (LPIPS)**: `draft15 = {summary['imprint_cover_lpips_mean']['draft15']:.4f}`, `openloop = {summary['imprint_cover_lpips_mean']['openloop']:.4f}`",
        "",
        "## Head-to-Head Locked `test64` Table (Full End-to-End Pass / N)",
        "",
        "| Condition | OpenLoop + Legacy Lab | OpenLoop + VLM/CLIP | **ClaimBind Draft15 (Full VLM+Spatial)** | Draft15 Exact Cert | Draft15 Local Contradicted / Spatial Mismatch |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in conditions:
        o = summary["arms"]["openloop"].get(cond)
        d = summary["arms"]["draft15"].get(cond)
        if not o or not d:
            continue
        lines.append(
            f"| {cond} | {o['full_legacy_lab_pass']}/{o['n']} ({100*o['full_legacy_rate']:.1f}%) "
            f"| {o['full_vlm_pass']}/{o['n']} ({100*o['full_vlm_rate']:.1f}%) "
            f"| **{d['full_vlm_pass']}/{d['n']} ({100*d['full_vlm_rate']:.1f}%)** "
            f"| {d['exact_cert']}/{d['n']} ({100*d['exact_cert_rate']:.1f}%) "
            f"| {d['any_contradicted']}/{d['n']} contra · {d['any_spatial_mismatch']}/{d['n']} spatial |"
        )
    lines += [
        "",
        f"- **Clean vs ImprintStrong `G32` AUROC**: `OpenLoop = {summary['arms']['openloop']['auroc_clean_vs_imprint_g']}`, **`ClaimBind Draft15 = {summary['arms']['draft15']['auroc_clean_vs_imprint_g']}`**",
        "",
        "## Sample Human-Readable Forensic Verdicts (`ClaimBind Draft15`)",
        "",
    ]
    for ex in summary["sample_forensic_explanations"]:
        lines.append(f"- **[{ex['condition']} | id={ex['id']} | verdict=`{ex['verdict']}` | G_soft=`{ex['g_soft_cos']}`]** `{ex['caption']}`")
        for s in ex["explanations"]:
            lines.append(f"  - {s}")

    (out_dir / "claimbind_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ClaimBind] DONE in {time.time() - t0:.1f}s! Report written to {out_dir / 'claimbind_report.md'}", flush=True)


if __name__ == "__main__":
    main()
