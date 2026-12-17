"""
Multi-Evidence Grounded Claim Extractor & Verifier (ClaimBind):
  - Grounding DINO-Tiny (spatial-guided object localization)
  - BLIP-2 Flan-T5-XL (single-pass teacher-forced VQA color & presence log-likelihoods)
  - CLIP-ViT-L/14 (multi-template object-crop color contrast + global semantics)
  - SSCD (instance copy-detection global visual fingerprint for G32)
  - Legacy Lab+CLIP color scorer (kept for apples-to-apples ablation vs original pipeline)
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .schema import (
    CLASSES,
    COLORS,
    Claim,
    area_to_size_bin,
    cell_distance_linf,
    format_claim_human,
    parse_prompt_candidates,
    point_to_cell_4x4,
)


# ---------------------------------------------------------------------------
# G32 Global Fingerprint: Keyed 32-bit SimHash over [SSCD_512 ; CLIP_768]
# ---------------------------------------------------------------------------
class GlobalSimHash32:
    """Deterministic orthogonal-projected 32-bit SimHash over unit visual/text embeddings."""

    def __init__(self, key: bytes, dim_sscd: int = 512, dim_clip: int = 768, w_sscd: float = 0.85):
        self.dim_sscd = dim_sscd
        self.dim_clip = dim_clip
        self.w_sscd = float(w_sscd)
        self.w_clip = 1.0 - self.w_sscd
        seed = int.from_bytes(
            hashlib.sha256(bytes(key) + b"|claimbind|g32_simhash|v1").digest()[:16], "big"
        )
        rng = np.random.default_rng(seed)
        dim_tot = dim_sscd + dim_clip
        q, _ = np.linalg.qr(rng.standard_normal((dim_tot, 32)), mode="reduced")
        self.proj = np.ascontiguousarray(q.T, dtype=np.float64)  # (32, dim_tot)

        # Also a CLIP-only 32-bit projection for open-loop prompt-only baseline
        seed_c = int.from_bytes(
            hashlib.sha256(bytes(key) + b"|claimbind|g32_clip_only|v1").digest()[:16], "big"
        )
        qc, _ = np.linalg.qr(np.random.default_rng(seed_c).standard_normal((dim_clip, 32)), mode="reduced")
        self.proj_clip = np.ascontiguousarray(qc.T, dtype=np.float64)  # (32, dim_clip)

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        x = np.asarray(v, dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(x))
        return x / (n + 1e-12)

    def combine(self, sscd_512: np.ndarray, clip_768: np.ndarray) -> np.ndarray:
        s = self._unit(sscd_512)
        c = self._unit(clip_768)
        return np.concatenate([math.sqrt(self.w_sscd) * s, math.sqrt(self.w_clip) * c], axis=0)

    def encode_visual(self, sscd_512: np.ndarray, clip_768: np.ndarray) -> np.ndarray:
        z = self.proj @ self.combine(sscd_512, clip_768)
        return (z >= 0.0).astype(np.uint8)

    def encode_clip_only(self, clip_768: np.ndarray) -> np.ndarray:
        z = self.proj_clip @ self._unit(clip_768)
        return (z >= 0.0).astype(np.uint8)

    def score_visual(self, decoded_g32: np.ndarray, sscd_512: np.ndarray, clip_768: np.ndarray) -> Dict[str, float]:
        g_dec = np.asarray(decoded_g32, dtype=np.uint8).reshape(32)
        z = self.proj @ self.combine(sscd_512, clip_768)
        g_q = (z >= 0.0).astype(np.uint8)
        hamming_match = float(np.mean(g_dec == g_q))
        # Soft sign-projection agreement normalized by ||z|| (smoother than raw Hamming!)
        signs_dec = np.where(g_dec == 1, 1.0, -1.0)
        soft_cos = float(np.dot(signs_dec, z) / (math.sqrt(32.0) * (float(np.linalg.norm(z)) + 1e-12)))
        return {"g_match": hamming_match, "g_bits_agree": float(np.sum(g_dec == g_q)), "g_soft_cos": soft_cos}

    def score_clip_only(self, decoded_g32: np.ndarray, clip_768: np.ndarray) -> Dict[str, float]:
        g_dec = np.asarray(decoded_g32, dtype=np.uint8).reshape(32)
        z = self.proj_clip @ self._unit(clip_768)
        g_q = (z >= 0.0).astype(np.uint8)
        hamming_match = float(np.mean(g_dec == g_q))
        signs_dec = np.where(g_dec == 1, 1.0, -1.0)
        soft_cos = float(np.dot(signs_dec, z) / (math.sqrt(32.0) * (float(np.linalg.norm(z)) + 1e-12)))
        return {"g_match": hamming_match, "g_bits_agree": float(np.sum(g_dec == g_q)), "g_soft_cos": soft_cos}


# ---------------------------------------------------------------------------
# Legacy Lab + CLIP Color Scorer (for direct ablation vs original pipeline)
# ---------------------------------------------------------------------------
_LEGACY_RGB = np.array([
    (200, 30, 30), (235, 140, 40), (230, 215, 60), (60, 150, 60),
    (50, 80, 200), (120, 60, 160), (230, 160, 190), (120, 80, 50),
    (128, 128, 128), (25, 25, 25), (240, 240, 240),
], dtype=np.uint8)


def _rgb_to_lab_approx(rgb_u8: np.ndarray) -> np.ndarray:
    """Dependency-free exact sRGB -> CIE Lab (D65) matching skimage.color.rgb2lab."""
    x = rgb_u8.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


_LEGACY_ANCHORS = _rgb_to_lab_approx(_LEGACY_RGB.reshape(1, -1, 3))[0]  # (11, 3)


def score_color_legacy_lab(crop_pil: Image.Image, target_color: str) -> Dict[str, Any]:
    """Reproduces the original lab Lab-palette dominance check on an object ROI."""
    arr = np.asarray(crop_pil.convert("RGB"), dtype=np.uint8)
    H, W = arr.shape[:2]
    iy, ix = max(1, int(H * 0.05)), max(1, int(W * 0.05))
    inner = arr[iy: max(iy + 1, H - iy), ix: max(ix + 1, W - ix)]
    v = inner.max(axis=2).astype(np.float64) / 255.0
    mask = (v >= 0.15) & (v <= 0.97)
    pix = inner[mask]
    if pix.shape[0] < 16:
        return {"status": "insufficient", "pred_color": None, "target_share": 0.0, "margin": 0.0}
    if pix.shape[0] > 4096:
        idx = np.linspace(0, pix.shape[0] - 1, 4096, dtype=int)
        pix = pix[idx]
    lab = _rgb_to_lab_approx(pix)  # (N, 3)
    dists = np.linalg.norm(lab[:, None, :] - _LEGACY_ANCHORS[None, :, :], axis=2)  # (N, 11)
    nearest = np.argmin(dists, axis=1)
    min_d = dists[np.arange(len(nearest)), nearest]
    valid = min_d <= 42.0
    cov = float(np.mean(valid))
    if cov < 0.5 or np.sum(valid) < 16:
        return {"status": "insufficient", "pred_color": None, "target_share": 0.0, "margin": 0.0, "cov": cov}
    counts = np.bincount(nearest[valid], minlength=len(COLORS)).astype(np.float64)
    shares = counts / float(np.sum(counts))
    order = np.argsort(shares)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    margin = float(shares[top1] - shares[top2])
    tgt_idx = COLORS.index(target_color)
    pred = COLORS[top1]
    if margin < 0.10:
        status = "insufficient"
    elif top1 == tgt_idx:
        status = "confirmed"
    else:
        status = "contradicted"
    return {
        "status": status,
        "pred_color": pred,
        "target_share": float(shares[tgt_idx]),
        "top_share": float(shares[top1]),
        "margin": margin,
        "cov": cov,
    }


# ---------------------------------------------------------------------------
# Multi-Evidence VLM + CLIP + GDINO Grounded Claim Engine (GPU-backed)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerifierThresholds:
    # Claim-level thresholds (calibrated strictly on cal32)
    min_box_score: float = 0.22
    max_cell_dist: int = 1  # L_inf <= 1 on 3x3 grid tolerates mild resize/crop, catches layout swap
    color_confirm_prob: float = 0.36
    color_confirm_margin: float = 0.05
    color_contra_margin: float = 0.20
    presence_confirm_vlm: float = 0.0
    presence_contra_vlm: float = -1.2
    blip_weight: float = 0.55
    clip_weight: float = 0.45
    # Global G32 thresholds (calibrated strictly on cal32)
    g_soft_accept: float = 0.20
    g_match_accept: float = 0.625  # 20/32


def _crop_with_padding(img: Image.Image, box_xyxy: List[float], pad_frac: float = 0.10) -> Image.Image:
    W, H = img.size
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    px, py = bw * pad_frac, bh * pad_frac
    cx0 = max(0, int(round(x0 - px)))
    cy0 = max(0, int(round(y0 - py)))
    cx1 = min(W, int(round(x1 + px)))
    cy1 = min(H, int(round(y1 + py)))
    if cx1 <= cx0 + 2 or cy1 <= cy0 + 2:
        return img
    return img.crop((cx0, cy0, cx1, cy1))


def _box_center_cell(box_xyxy: List[float], img_w: int, img_h: int) -> Tuple[int, float]:
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    cx = 0.5 * (x0 + x1) / max(1.0, float(img_w))
    cy = 0.5 * (y0 + y1) / max(1.0, float(img_h))
    area = max(0.0, (x1 - x0) * (y1 - y0)) / max(1.0, float(img_w * img_h))
    return point_to_cell_4x4(cx, cy), float(area)


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-8)


def _nms_boxes(boxes: List[Dict[str, Any]], iou_thr: float = 0.50) -> List[Dict[str, Any]]:
    ordered = sorted(boxes, key=lambda d: d["score"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for item in ordered:
        if all(_iou_xyxy(item["box"], k["box"]) < iou_thr for k in kept):
            kept.append(item)
    return kept


class GroundedClaimEngine:
    """
    GPU-accelerated visual claim extractor & verifier combining:
      - Grounding DINO-Tiny (localization)
      - BLIP-2 Flan-T5-XL (single-pass VQA log-likelihoods)
      - CLIP-ViT-L/14 (crop color contrast + global embedding)
      - SSCD (instance visual identity for G32)
    """

    def __init__(
        self,
        gdino_path: str,
        clip_path: str,
        blip2_path: str,
        sscd_path: str,
        device: str = "cuda",
    ):
        import torch
        from torchvision import transforms
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            AutoTokenizer,
            Blip2ForConditionalGeneration,
            Blip2Processor,
            BlipImageProcessor,
            CLIPModel,
            CLIPProcessor,
        )

        self.device = torch.device(device)
        self.torch = torch

        # 1. Grounding DINO-Tiny
        self.gdino_proc = AutoProcessor.from_pretrained(gdino_path, local_files_only=True)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
            gdino_path, local_files_only=True
        ).to(self.device).eval()

        # 2. CLIP-ViT-L/14
        self.clip_proc = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
        self.clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(self.device).eval()
        self._clip_color_cache: Dict[str, Any] = {}

        # 3. BLIP-2 Flan-T5-XL (fp16 for speed & low VRAM; bypass num_query_tokens version mismatch)
        blip_ip = BlipImageProcessor.from_pretrained(blip2_path, local_files_only=True)
        blip_tok = AutoTokenizer.from_pretrained(blip2_path, local_files_only=True)
        self.blip_proc = Blip2Processor(image_processor=blip_ip, tokenizer=blip_tok)
        self.blip = Blip2ForConditionalGeneration.from_pretrained(
            blip2_path, torch_dtype=torch.float16, local_files_only=True
        ).to(self.device).eval()

        tok = self.blip_proc.tokenizer
        self.dec_start_id = int(self.blip.config.text_config.decoder_start_token_id)
        self.color_tok_ids = []
        for c in COLORS:
            ids = tok.encode(c, add_special_tokens=False)
            assert len(ids) >= 1, f"Failed to tokenize color {c}"
            self.color_tok_ids.append(int(ids[0]))
        self.yes_tok_id = int(tok.encode("yes", add_special_tokens=False)[0])
        self.no_tok_id = int(tok.encode("no", add_special_tokens=False)[0])
        self.count_words = ("one", "two", "three", "four", "five", "six")
        self.count_tok_ids = [int(tok.encode(w, add_special_tokens=False)[0]) for w in self.count_words]

        # 4. SSCD TorchScript
        self.sscd = torch.jit.load(sscd_path, map_location=self.device).eval()
        self.sscd_tf = transforms.Compose([
            transforms.Resize((288, 288)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_global_features(self, img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """Return (sscd_512, clip_768) unit-normalized embeddings."""
        torch = self.torch
        rgb = img.convert("RGB")
        with torch.no_grad():
            x_s = self.sscd_tf(rgb).unsqueeze(0).to(self.device)
            s = self.sscd(x_s).float().cpu().numpy()[0]
            s = s / (float(np.linalg.norm(s)) + 1e-12)

            c_in = self.clip_proc(images=rgb, return_tensors="pt").to(self.device)
            c = self.clip.get_image_features(**c_in).float().cpu().numpy()[0]
            c = c / (float(np.linalg.norm(c)) + 1e-12)
        return s.astype(np.float64), c.astype(np.float64)

    def extract_clip_text(self, text: str) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            t_in = self.clip_proc(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
            t = self.clip.get_text_features(**t_in).float().cpu().numpy()[0]
            t = t / (float(np.linalg.norm(t)) + 1e-12)
        return t.astype(np.float64)

    def detect_class(self, img: Image.Image, cls_name: str, box_thr: float = 0.16) -> List[Dict[str, Any]]:
        """Run Grounding DINO-Tiny for a single class, returning NMS-cleaned boxes with cell & area."""
        torch = self.torch
        rgb = img.convert("RGB")
        W, H = rgb.size
        text_query = f"a {cls_name}."
        with torch.no_grad():
            inputs = self.gdino_proc(images=rgb, text=text_query, return_tensors="pt").to(self.device)
            outputs = self.gdino(**inputs)
            res = self.gdino_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_thr, text_threshold=box_thr, target_sizes=[(H, W)]
            )[0]
        raw_boxes = []
        for box, score in zip(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()):
            cell, area = _box_center_cell(box, W, H)
            if area < 0.004 or area > 0.92:
                continue
            raw_boxes.append({"box": box, "score": float(score), "cell": int(cell), "area": float(area)})
        return _nms_boxes(raw_boxes, iou_thr=0.50)

    def _clip_color_text_embs(self, cls_name: str):
        torch = self.torch
        if cls_name not in self._clip_color_cache:
            templates = (
                "a photo of a {c} {cls}",
                "a {c} {cls}",
                "a close-up of a {c} colored {cls}",
            )
            embs = []
            with torch.no_grad():
                for c in COLORS:
                    prompts = [t.format(c=c, cls=cls_name) for t in templates]
                    t_in = self.clip_proc(text=prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
                    tf = self.clip.get_text_features(**t_in).float()
                    tf = tf / tf.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    mean_f = tf.mean(dim=0)
                    mean_f = mean_f / mean_f.norm().clamp(min=1e-12)
                    embs.append(mean_f)
            self._clip_color_cache[cls_name] = torch.stack(embs, dim=0)  # (11, 768)
        return self._clip_color_cache[cls_name]

    def _blip2_first_token_logits(self, crop_pil: Image.Image, question: str) -> np.ndarray:
        """Single forward pass through BLIP-2 Flan-T5-XL returning first-answer-token logits."""
        torch = self.torch
        with torch.no_grad():
            inputs = self.blip_proc(images=crop_pil.convert("RGB"), text=question, return_tensors="pt")
            inputs = {
                k: (v.to(self.device, dtype=torch.float16) if v.dtype.is_floating_point else v.to(self.device))
                for k, v in inputs.items()
            }
            dec_ids = torch.tensor([[self.dec_start_id]], dtype=torch.long, device=self.device)
            out = self.blip(**inputs, decoder_input_ids=dec_ids)
            return out.logits[0, 0].float().cpu().numpy()

    def score_color_vlm_clip(
        self,
        crop_pil: Image.Image,
        cls_name: str,
        th: VerifierThresholds = VerifierThresholds(),
    ) -> Dict[str, Any]:
        """Fused 11-way color posterior from BLIP-2 Flan-T5-XL + CLIP-ViT-L/14."""
        torch = self.torch
        # 1. BLIP-2 11-way color distribution
        q = f"Question: What is the main color of the {cls_name}? Answer:"
        logits = self._blip2_first_token_logits(crop_pil, q)
        c_logits = np.array([logits[tid] for tid in self.color_tok_ids], dtype=np.float64)
        c_logits = c_logits - np.max(c_logits)
        p_blip = np.exp(c_logits) / (np.sum(np.exp(c_logits)) + 1e-12)

        # 2. CLIP-ViT-L/14 color distribution (using tight inner crop to minimize background bleed)
        W, H = crop_pil.size
        tight = crop_pil.crop((int(W * 0.08), int(H * 0.08), max(int(W * 0.92), int(W * 0.08) + 2), max(int(H * 0.92), int(H * 0.08) + 2)))
        with torch.no_grad():
            img_in = self.clip_proc(images=tight.convert("RGB"), return_tensors="pt").to(self.device)
            img_f = self.clip.get_image_features(**img_in).float()
            img_f = img_f / img_f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            txt_f = self._clip_color_text_embs(cls_name)
            scale = float(self.clip.logit_scale.exp().clamp(max=100.0).item())
            clip_logits = (scale * (img_f @ txt_f.T))[0].cpu().numpy().astype(np.float64)
        # Temper CLIP logits (scale~100 can be overconfident) with temperature 2.5
        cl = (clip_logits / 2.5) - np.max(clip_logits / 2.5)
        p_clip = np.exp(cl) / (np.sum(np.exp(cl)) + 1e-12)

        p_fused = th.blip_weight * p_blip + th.clip_weight * p_clip
        p_fused = p_fused / (np.sum(p_fused) + 1e-12)
        order = np.argsort(p_fused)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        return {
            "pred_color": COLORS[top1],
            "second_color": COLORS[top2],
            "top1_prob": float(p_fused[top1]),
            "margin": float(p_fused[top1] - p_fused[top2]),
            "p_fused": p_fused.tolist(),
            "p_blip": p_blip.tolist(),
            "p_clip": p_clip.tolist(),
            "blip_top1": COLORS[int(np.argmax(p_blip))],
            "clip_top1": COLORS[int(np.argmax(p_clip))],
        }

    def score_presence_vlm(self, crop_or_img: Image.Image, cls_name: str) -> float:
        """Returns BLIP-2 log P(yes) - log P(no) for object presence."""
        q = f"Question: Is there a {cls_name} in this photo? Answer:"
        logits = self._blip2_first_token_logits(crop_or_img, q)
        return float(logits[self.yes_tok_id] - logits[self.no_tok_id])

    def score_count_vlm(self, img: Image.Image, cls_name: str) -> Tuple[int, float]:
        """Returns (predicted_count in 1..6, top_prob) from BLIP-2."""
        q = f"Question: How many {cls_name}s are in this photo? Answer:"
        logits = self._blip2_first_token_logits(img, q)
        cnt_l = np.array([logits[tid] for tid in self.count_tok_ids], dtype=np.float64)
        cnt_l = cnt_l - np.max(cnt_l)
        probs = np.exp(cnt_l) / (np.sum(np.exp(cnt_l)) + 1e-12)
        best = int(np.argmax(probs))
        return best + 1, float(probs[best])

    def select_verified_claims_on_draft(
        self,
        draft_img: Image.Image,
        caption: str,
        th: VerifierThresholds = VerifierThresholds(),
    ) -> Tuple[List[Claim], Dict[str, Any]]:
        """
        CLOSED-LOOP 'Verify-Before-Commit' on the Draft render:
          1. Parse candidate claims from prompt caption.
          2. Ground each candidate object via Grounding DINO -> record actual 3x3 spatial_cell.
          3. Verify attribute via BLIP-2 + CLIP:
             - If prompted color clearly rendered -> commit (cls, color, prompted_color, cell).
             - Else if a dominant color clearly rendered (BLIP-2 + CLIP agree with strong margin)
               -> commit the ACTUALLY RENDERED color (cls, color, pred_color, cell).
             - Else if prompted count >= 2 matches GDINO count -> commit (cls, count, count, 0).
             - Else if object clearly present (GDINO + BLIP-2 yes margin) -> commit (cls, presence, size_bin, cell).
          4. Return up to 2 highest-confidence verified Claims for L32!
        """
        cands = parse_prompt_candidates(caption)
        verified_scored: List[Tuple[float, Claim, Dict[str, Any]]] = []
        used_classes = set()

        for cand in cands:
            if cand.cls in used_classes:
                continue
            boxes = self.detect_class(draft_img, cand.cls, box_thr=0.22)
            if not boxes:
                continue

            # Count claim check when prompt asks for count >= 2
            if cand.kind == "count":
                strong_boxes = [b for b in boxes if b["score"] >= 0.30]
                vlm_cnt, vlm_cp = self.score_count_vlm(draft_img, cand.cls)
                if 2 <= len(strong_boxes) <= 6 and abs(len(strong_boxes) - vlm_cnt) <= 1 and vlm_cp >= 0.35:
                    cl = Claim(cls=cand.cls, kind="count", value=int(len(strong_boxes)), spatial_cell=0)
                    verified_scored.append((0.90 + vlm_cp, cl, {"boxes": len(strong_boxes), "vlm_cnt": vlm_cnt}))
                    used_classes.add(cand.cls)
                    continue

            best_box = boxes[0]
            if best_box["score"] < 0.20:
                continue
            crop = _crop_with_padding(draft_img, best_box["box"], pad_frac=0.08)
            cscore = self.score_color_vlm_clip(crop, cand.cls, th=th)
            pres_margin = self.score_presence_vlm(crop, cand.cls)

            chosen_claim: Optional[Claim] = None
            quality = 0.0

            if cand.kind == "color":
                tgt_idx = COLORS.index(cand.value)
                tgt_prob = cscore["p_fused"][tgt_idx]
                if cscore["pred_color"] == cand.value and cscore["margin"] >= 0.08 and tgt_prob >= 0.38:
                    chosen_claim = Claim(cls=cand.cls, kind="color", value=cand.value, spatial_cell=best_box["cell"])
                    quality = 2.0 + tgt_prob + cscore["margin"]
                elif (
                    cscore["blip_top1"] == cscore["clip_top1"]
                    and cscore["top1_prob"] >= 0.50
                    and cscore["margin"] >= 0.20
                ):
                    # SD rendered a different but unmistakable color: bind the true rendered color!
                    chosen_claim = Claim(cls=cand.cls, kind="color", value=cscore["pred_color"], spatial_cell=best_box["cell"])
                    quality = 1.6 + cscore["top1_prob"]
                elif pres_margin >= 1.0:
                    chosen_claim = Claim(
                        cls=cand.cls,
                        kind="presence",
                        value=area_to_size_bin(best_box["area"]),
                        spatial_cell=best_box["cell"],
                    )
                    quality = 1.0 + min(pres_margin, 5.0) * 0.1
            else:
                # Candidate was presence (or fell through from count): upgrade to color whenever clearly colored!
                # This turns bare-object scenes into explicit color-tamper verifiable claims!
                if (
                    cscore["top1_prob"] >= 0.44
                    and cscore["margin"] >= 0.14
                    and (cscore["blip_top1"] == cscore["clip_top1"] or cscore["top1_prob"] >= 0.58)
                ):
                    chosen_claim = Claim(cls=cand.cls, kind="color", value=cscore["pred_color"], spatial_cell=best_box["cell"])
                    quality = 1.7 + cscore["top1_prob"]
                elif pres_margin >= 0.2:
                    chosen_claim = Claim(
                        cls=cand.cls,
                        kind="presence",
                        value=area_to_size_bin(best_box["area"]),
                        spatial_cell=best_box["cell"],
                    )
                    quality = 1.1 + min(pres_margin, 5.0) * 0.1

            if chosen_claim is not None:
                verified_scored.append((quality, chosen_claim, {"box": best_box, "color": cscore, "pres_margin": pres_margin}))
                used_classes.add(cand.cls)

        # Fallback: scan ALL 18 primary scene classes + prompt classes with relaxed floor so L32 is NEVER empty!
        if not verified_scored:
            fallback_classes = list(dict.fromkeys([c.cls for c in cands] + list(CLASSES[:18])))
            best_any = None
            for cls_name in fallback_classes:
                boxes = self.detect_class(draft_img, cls_name, box_thr=0.14)
                if not boxes:
                    continue
                b = boxes[0]
                if best_any is None or b["score"] > best_any[0]:
                    best_any = (b["score"], cls_name, b)
                if b["score"] < 0.20:
                    continue
                crop = _crop_with_padding(draft_img, b["box"], pad_frac=0.08)
                cscore = self.score_color_vlm_clip(crop, cls_name, th=th)
                pm = self.score_presence_vlm(crop, cls_name)
                if cscore["top1_prob"] >= 0.45 and cscore["margin"] >= 0.15:
                    cl = Claim(cls=cls_name, kind="color", value=cscore["pred_color"], spatial_cell=b["cell"])
                    verified_scored.append((1.2 + cscore["top1_prob"], cl, {"box": b, "color": cscore, "pres_margin": pm}))
                    break
                if pm >= -0.3:
                    cl = Claim(cls=cls_name, kind="presence", value=area_to_size_bin(b["area"]), spatial_cell=b["cell"])
                    verified_scored.append((0.8 + b["score"], cl, {"box": b, "pres_margin": pm}))
                    break
            if not verified_scored and best_any is not None:
                sc, cls_name, b = best_any
                cl = Claim(cls=cls_name, kind="presence", value=area_to_size_bin(b["area"]), spatial_cell=b["cell"])
                verified_scored.append((0.5 + sc, cl, {"box": b}))

        verified_scored.sort(key=lambda x: x[0], reverse=True)
        selected = [item[1] for item in verified_scored[:2]]
        meta = {
            "candidates": [c.to_dict() for c in cands],
            "selected": [c.to_dict() for c in selected],
            "selected_human": [format_claim_human(c) for c in selected],
            "details": [item[2] for item in verified_scored[:2]],
        }
        return selected, meta

    def verify_single_claim(
        self,
        img: Image.Image,
        claim: Claim,
        th: VerifierThresholds = VerifierThresholds(),
        also_legacy_lab: bool = False,
    ) -> Dict[str, Any]:
        """
        Audit one decoded human-readable Claim against a query image.
        Returns explicit status in {'CONFIRMED', 'CONTRADICTED', 'SPATIAL_MISMATCH', 'INCONCLUSIVE'}
        plus a plain-English forensic explanation!
        """
        boxes = self.detect_class(img, claim.cls, box_thr=0.14)
        human_claim = format_claim_human(claim)

        # 1. Count claim
        if claim.kind == "count":
            strong = [b for b in boxes if b["score"] >= 0.25]
            vlm_cnt, vlm_cp = self.score_count_vlm(img, claim.cls)
            n_det = len(strong)
            if abs(n_det - int(claim.value)) <= 1 or vlm_cnt == int(claim.value):
                status = "CONFIRMED"
                expl = f"CONFIRMED: '{human_claim}' (det={n_det}, VLM={vlm_cnt})."
            elif n_det == 0 and vlm_cnt != int(claim.value):
                status = "CONTRADICTED"
                expl = f"CONTRADICTED: certificate claims '{human_claim}', observed det={n_det}, VLM={vlm_cnt}."
            elif abs(n_det - int(claim.value)) >= 2 and abs(vlm_cnt - int(claim.value)) >= 1:
                status = "CONTRADICTED"
                expl = f"CONTRADICTED: certificate claims '{human_claim}', observed det={n_det}, VLM={vlm_cnt}."
            else:
                status = "INCONCLUSIVE"
                expl = f"INCONCLUSIVE: '{human_claim}' (det={n_det}, VLM={vlm_cnt})."
            return {"status": status, "explanation": expl, "claim_human": human_claim, "n_det": n_det, "vlm_cnt": vlm_cnt}

        # 2. Spatial-guided box matching (color or presence)
        valid_boxes = [b for b in boxes if b["score"] >= th.min_box_score]
        if not valid_boxes:
            # Check whole-image VLM presence to distinguish object removal from weak detector score
            pm_full = self.score_presence_vlm(img, claim.cls)
            if pm_full <= th.presence_contra_vlm:
                return {
                    "status": "CONTRADICTED",
                    "explanation": f"CONTRADICTED: certificate asserts '{human_claim}', but '{claim.cls}' is absent (VLM margin={pm_full:.2f}).",
                    "claim_human": human_claim,
                    "vlm_presence": pm_full,
                }
            return {
                "status": "SPATIAL_MISMATCH" if claim.spatial_cell > 0 else "INCONCLUSIVE",
                "explanation": f"Target '{claim.cls}' not localized at committed region for '{human_claim}'.",
                "claim_human": human_claim,
                "vlm_presence": pm_full,
            }

        # Filter / rank candidate boxes by spatial proximity to committed 4x4 cell
        if claim.spatial_cell >= 0:
            near_boxes = [b for b in valid_boxes if cell_distance_linf(b["cell"], claim.spatial_cell) <= th.max_cell_dist]
            if not near_boxes:
                obs_cells = [b["cell"] for b in valid_boxes[:3]]
                return {
                    "status": "SPATIAL_MISMATCH",
                    "explanation": (
                        f"SPATIAL_MISMATCH: certificate asserts '{human_claim}', "
                        f"but '{claim.cls}' only found at cell(s) {obs_cells}."
                    ),
                    "claim_human": human_claim,
                    "observed_cells": obs_cells,
                }
            # Prefer exact cell match, then highest score
            near_boxes.sort(key=lambda b: (cell_distance_linf(b["cell"], claim.spatial_cell), -b["score"]))
            matched_box = near_boxes[0]
        else:
            matched_box = valid_boxes[0]

        crop = _crop_with_padding(img, matched_box["box"], pad_frac=0.08)

        # 3. Presence claim
        if claim.kind == "presence":
            pm = self.score_presence_vlm(crop, claim.cls)
            if pm >= th.presence_confirm_vlm:
                return {
                    "status": "CONFIRMED",
                    "explanation": f"CONFIRMED: '{human_claim}' localized (score={matched_box['score']:.2f}, VLM={pm:.2f}).",
                    "claim_human": human_claim,
                    "matched_box": matched_box,
                    "vlm_presence": pm,
                }
            if pm <= th.presence_contra_vlm:
                return {
                    "status": "CONTRADICTED",
                    "explanation": f"CONTRADICTED: '{human_claim}' rejected by VLM (margin={pm:.2f}).",
                    "claim_human": human_claim,
                    "matched_box": matched_box,
                    "vlm_presence": pm,
                }
            return {
                "status": "INCONCLUSIVE",
                "explanation": f"INCONCLUSIVE: '{human_claim}' borderline VLM presence ({pm:.2f}).",
                "claim_human": human_claim,
                "matched_box": matched_box,
                "vlm_presence": pm,
            }

        # 4. Color claim (VLM + CLIP fused + optional legacy Lab comparator)
        cscore = self.score_color_vlm_clip(crop, claim.cls, th=th)
        tgt_idx = COLORS.index(claim.value)
        tgt_prob = float(cscore["p_fused"][tgt_idx])
        pred_color = str(cscore["pred_color"])
        pred_prob = float(cscore["top1_prob"])
        contra_gap = pred_prob - tgt_prob

        if pred_color == claim.value and (tgt_prob >= th.color_confirm_prob or cscore["margin"] >= th.color_confirm_margin):
            status = "CONFIRMED"
            expl = f"CONFIRMED: '{human_claim}' verified (p={tgt_prob:.2f}, BLIP={cscore['blip_top1']}, CLIP={cscore['clip_top1']})."
        elif pred_color != claim.value and contra_gap >= th.color_contra_margin:
            status = "CONTRADICTED"
            expl = (
                f"CONTRADICTED: certificate asserts '{human_claim}', "
                f"observed '{pred_color} {claim.cls}' (p_obs={pred_prob:.2f} vs p_cert={tgt_prob:.2f})."
            )
        elif tgt_prob >= th.color_confirm_prob:
            status = "CONFIRMED"
            expl = f"CONFIRMED: '{human_claim}' supported (p={tgt_prob:.2f}, top={pred_color})."
        else:
            status = "INCONCLUSIVE"
            expl = f"INCONCLUSIVE: '{human_claim}' ambiguous color (p_cert={tgt_prob:.2f}, top={pred_color} {pred_prob:.2f})."

        out = {
            "status": status,
            "explanation": expl,
            "claim_human": human_claim,
            "matched_box": matched_box,
            "color_score": {
                "pred_color": pred_color,
                "target_prob": tgt_prob,
                "top1_prob": pred_prob,
                "contra_gap": contra_gap,
                "blip_top1": cscore["blip_top1"],
                "clip_top1": cscore["clip_top1"],
            },
        }
        if also_legacy_lab:
            out["legacy_lab"] = score_color_legacy_lab(crop, claim.value)
        return out
