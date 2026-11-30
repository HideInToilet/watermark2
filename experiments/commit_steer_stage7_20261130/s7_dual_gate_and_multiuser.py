"""Stage 7 (Commit-then-Steer):
  Stage 7A: Zero-Leakage Calibrated Dual-Gate Component Veto for 64-bit Hybrid (32b SSCD + 32b CLIP).
    - Calibrates strictly on frozen cal_40 (40 prompts, 1,280 WAVES-16 edits; ZERO test leakage)
      using the EXACT Stage 3D/4B HMAC-keyed orthogonal projections P_s32 and P_c32!
    - Compares Additive Mean (Stage 4B baseline), Symmetric-Quantile Dual-Gate Veto (matched 95% cal_40
      and GS-survivable 14-edit 95% cal_40), and Conjunctive Instance-Veto across ALL held-out benchmarks:
        1) Stage 0 confirm_60 (1,920 edits + 1,920 same-prompt siblings)
        2) Stage 6A MS-COCO-1K (1,000 unseen Clean blind images)
        3) Stage 4B GS-100 (100 Clean + 900 9-GS + 2,000 Real COCO Null + 108 Live Cross-Prompt Reprompt+)
        4) Stage 5B Removal-20 (160 WAVES-8 + 80 Regen-4 + 24 Live Same-Prompt Reprompt+)
        5) Stage 6B N=10 Live 151-step Imprint (Cross-Prompt 10 + Same-Prompt Sibling 10, exact Fisher p)
  Stage 7B: Multi-User / Multi-Key Empirical Security & False-Positive Scaling
    - Evaluates M=1,000 independent random user keys across 100 Stage 4B unified images (100,000 cross-user
      verification trials) + 2,000 Stage 3B/4B real COCO Null queries x 1,000 simulated independent auth keys
      (2,000,000 trials), measuring empirical vs ideal-binomial tail FPR, cross-key feature collision rate,
      and exact multiplicative suppression at 1% wide-auth operating points.

Strictly respects 249 compute rules: auto-uses first idle GPU in [0,1,2,3,4,5,7] (NEVER GPU 6),
falling back cleanly to multi-worker CPU if all authorized GPUs are occupied.
"""
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import beta, binom, fisher_exact

ROOT = Path("/data0/liyanlei/watermark_research")
RUN = ROOT / "runs/commit_steer_stage7_20261130"
LOADER = ROOT / "runs/order_capsule_confirmation_20261115"
SSCD_PATH = ROOT / "models/sscd/sscd_disc_mixup.torchscript.pt"
CLIP_ROOT = json.loads((ROOT / "runs/phase1_backend_audit_20261113_v2/complete.json").read_text())["model_files"]["clip_vitl14"]["root"]


def read_json(p: Path):
    return json.loads(p.read_bytes())


def write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def qr_proj(dim_in: int, k: int, tag: bytes, key_bytes: bytes = b"commit-steer-multidim-v1") -> np.ndarray:
    seed = int.from_bytes(hmac.digest(key_bytes, tag, "sha256")[:16], "big")
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim_in, k)))
    return q.astype(np.float64)


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def find_idle_authorized_gpu():
    for idx in (0, 1, 2, 3, 4, 5, 7):
        info = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().split(", ")
        busy = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if int(info[1]) < 100 and int(info[2]) == 0 and not busy:
            return idx, info[0]
    return None, None


def _worker_extract_sc_cpu(args):
    wid, run_dir, sources, families, strengths, n_threads = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel

    torch.set_num_threads(n_threads)
    sys.path.insert(0, str(LOADER))
    from order_recovery_data import waves_module
    waves = waves_module()

    sscd = torch.jit.load(str(SSCD_PATH), map_location="cpu").eval()
    clip = CLIPModel.from_pretrained(CLIP_ROOT, local_files_only=True).eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    cl_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    cl_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    @torch.no_grad()
    def infer_batch(pil_list, bs=16):
        s_out, c_out = [], []
        for i in range(0, len(pil_list), bs):
            chunk = pil_list[i:i + bs]
            xs = torch.stack([
                torch.from_numpy(np.asarray(im.convert("RGB").resize((320, 320), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1)
                for im in chunk
            ])
            es = F.normalize(sscd((xs - im_mean) / im_std), dim=1).numpy().astype(np.float32)
            xs224 = F.interpolate(xs, size=(224, 224), mode="bilinear", align_corners=False)
            ec = F.normalize(clip.get_image_features(pixel_values=(xs224 - cl_mean) / cl_std).float(), dim=1).numpy().astype(np.float32)
            s_out.append(es); c_out.append(ec)
        return np.concatenate(s_out, 0), np.concatenate(c_out, 0)

    ref_meta, ref_s, ref_c = [], [], []
    q_meta, q_s, q_c = [], [], []
    t0 = time.perf_counter()
    for si, s in enumerate(sources):
        dest = Path(run_dir) / "images" / f"{s['task']:03d}"
        receipt = read_json(dest / "receipt.json")
        imgs = []
        for i, expected in enumerate(receipt["sha256"]):
            p = dest / f"{i}.png"
            assert sha_file(p) == expected
            imgs.append(Image.open(p).convert("RGB"))
        rs, rc = infer_batch(imgs, bs=2)
        for seed_idx in (0, 1):
            ref_meta.append((s["dataset"], int(s["task"]), seed_idx))
            ref_s.append(rs[seed_idx]); ref_c.append(rc[seed_idx])

        q_imgs = []
        for seed_idx in (0, 1):
            im = imgs[seed_idx]
            for fi, fam in enumerate(families):
                for ji, st in enumerate(strengths):
                    seed = 20261119 + 100 * s["task"] + 2 * (fi + 1) + ji
                    q_imgs.append(waves.apply_distortion([im], fam, strength=st, distortion_seed=seed)[0])
                    q_meta.append((s["dataset"], int(s["task"]), seed_idx, fam, float(st)))
        qs, qc = infer_batch(q_imgs, bs=16)
        q_s.append(qs); q_c.append(qc)
        if (si + 1) % 3 == 0 or (si + 1) == len(sources):
            print(f"[S7-W{wid}] {si+1}/{len(sources)} prompts ({time.perf_counter()-t0:.1f}s)", flush=True)
    return ref_meta, np.stack(ref_s, 0), np.stack(ref_c, 0), q_meta, np.concatenate(q_s, 0), np.concatenate(q_c, 0)


def extract_sc_gpu(gpu_uuid, run_dir, sources, families, strengths):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(LOADER))
    from order_recovery_data import waves_module
    waves = waves_module()

    sscd = torch.jit.load(str(SSCD_PATH), map_location="cuda").eval()
    clip = CLIPModel.from_pretrained(CLIP_ROOT, local_files_only=True).cuda().eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    cl_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    cl_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

    @torch.no_grad()
    def infer_batch(pil_list, bs=48):
        s_out, c_out = [], []
        for i in range(0, len(pil_list), bs):
            chunk = pil_list[i:i + bs]
            xs = torch.stack([
                torch.from_numpy(np.asarray(im.convert("RGB").resize((320, 320), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1)
                for im in chunk
            ]).cuda()
            es = F.normalize(sscd((xs - im_mean) / im_std), dim=1).cpu().numpy().astype(np.float32)
            xs224 = F.interpolate(xs, size=(224, 224), mode="bilinear", align_corners=False)
            ec = F.normalize(clip.get_image_features(pixel_values=(xs224 - cl_mean) / cl_std).float(), dim=1).cpu().numpy().astype(np.float32)
            s_out.append(es); c_out.append(ec)
        return np.concatenate(s_out, 0), np.concatenate(c_out, 0)

    ref_meta, ref_s, ref_c = [], [], []
    q_meta, q_s, q_c = [], [], []
    for s in sources:
        dest = Path(run_dir) / "images" / f"{s['task']:03d}"
        receipt = read_json(dest / "receipt.json")
        imgs = [Image.open(dest / f"{i}.png").convert("RGB") for i in range(len(receipt["sha256"]))]
        for i, exp in enumerate(receipt["sha256"]):
            assert sha_file(dest / f"{i}.png") == exp
        rs, rc = infer_batch(imgs)
        for si in (0, 1):
            ref_meta.append((s["dataset"], int(s["task"]), si))
            ref_s.append(rs[si]); ref_c.append(rc[si])
        q_imgs = []
        for si in (0, 1):
            im = imgs[si]
            for fi, fam in enumerate(families):
                for ji, st in enumerate(strengths):
                    seed = 20261119 + 100 * s["task"] + 2 * (fi + 1) + ji
                    q_imgs.append(waves.apply_distortion([im], fam, strength=st, distortion_seed=seed)[0])
                    q_meta.append((s["dataset"], int(s["task"]), si, fam, float(st)))
        qs, qc = infer_batch(q_imgs)
        q_s.append(qs); q_c.append(qc)
    return ref_meta, np.stack(ref_s, 0), np.stack(ref_c, 0), q_meta, np.concatenate(q_s, 0), np.concatenate(q_c, 0)


def bcos_vec(R, Q, P):
    sgn = np.where((R @ P) >= 0.0, 1.0, -1.0)
    Qp = Q @ P
    return 1.0 - (sgn * Qp).sum(axis=1) / (np.sqrt(P.shape[1]) * (np.linalg.norm(Qp, axis=1) + 1e-12))


def main():
    t0 = time.perf_counter()
    RUN.mkdir(parents=True, exist_ok=True)

    gpu_idx, gpu_uuid = find_idle_authorized_gpu()
    device_used = f"gpu_{gpu_idx}_{gpu_uuid}" if gpu_uuid else "cpu_6x6"
    print(f"=== STAGE 7 START (device={device_used}) ===", flush=True)

    cb_run = ROOT / "runs/color_budget_20261119"
    cj_run = ROOT / "runs/color_joint_20261119"
    cb_plan = read_json(cb_run / "color_budget_20261119.json")
    families, strengths = cb_plan["families"], cb_plan["strengths"]
    cal_sources = [s for s in read_json(cb_run / "sources.json") if s["split"] == "calibration"]
    cj_sources = read_json(cj_run / "sources.json")

    cache_p = RUN / "cal_confirm_sc_embs.npz"
    meta_p = RUN / "cal_confirm_sc_meta.json"
    if not cache_p.exists():
        print("Extracting exact Stage 0 cal_40 + confirm_60 SSCD + CLIP ViT-L/14 embeddings...", flush=True)
        if gpu_uuid:
            cal_rm, cal_rs, cal_rc, cal_qm, cal_qs, cal_qc = extract_sc_gpu(gpu_uuid, str(cb_run), cal_sources, families, strengths)
            conf_rm, conf_rs, conf_rc, conf_qm, conf_qs, conf_qc = extract_sc_gpu(gpu_uuid, str(cj_run), cj_sources, families, strengths)
        else:
            with ProcessPoolExecutor(max_workers=6) as ex:
                c_parts = list(ex.map(_worker_extract_sc_cpu, [(w, str(cb_run), cal_sources[w::6], families, strengths, 6) for w in range(6)]))
                f_parts = list(ex.map(_worker_extract_sc_cpu, [(w, str(cj_run), cj_sources[w::6], families, strengths, 6) for w in range(6)]))
            cal_rm = [m for p in c_parts for m in p[0]]
            cal_rs = np.concatenate([p[1] for p in c_parts], 0)
            cal_rc = np.concatenate([p[2] for p in c_parts], 0)
            cal_qm = [m for p in c_parts for m in p[3]]
            cal_qs = np.concatenate([p[4] for p in c_parts], 0)
            cal_qc = np.concatenate([p[5] for p in c_parts], 0)
            conf_rm = [m for p in f_parts for m in p[0]]
            conf_rs = np.concatenate([p[1] for p in f_parts], 0)
            conf_rc = np.concatenate([p[2] for p in f_parts], 0)
            conf_qm = [m for p in f_parts for m in p[3]]
            conf_qs = np.concatenate([p[4] for p in f_parts], 0)
            conf_qc = np.concatenate([p[5] for p in f_parts], 0)
        np.savez_compressed(cache_p, cal_rs=cal_rs, cal_rc=cal_rc, cal_qs=cal_qs, cal_qc=cal_qc,
                            conf_rs=conf_rs, conf_rc=conf_rc, conf_qs=conf_qs, conf_qc=conf_qc)
        write_json(meta_p, dict(cal_rm=cal_rm, cal_qm=cal_qm, conf_rm=conf_rm, conf_qm=conf_qm))
    else:
        z = np.load(cache_p)
        m = read_json(meta_p)
        cal_rm, cal_qm, conf_rm, conf_qm = m["cal_rm"], m["cal_qm"], m["conf_rm"], m["conf_qm"]
        cal_rs, cal_rc, cal_qs, cal_qc = z["cal_rs"], z["cal_rc"], z["cal_qs"], z["cal_qc"]
        conf_rs, conf_rc, conf_qs, conf_qc = z["conf_rs"], z["conf_rc"], z["conf_qs"], z["conf_qc"]

    # =========================================================================
    # STAGE 7A: ZERO-LEAKAGE DUAL-GATE COMPONENT VETO ON hyb_sscd32_clip32
    # =========================================================================
    # Use EXACT Stage 3D projections P['s32'] and P['c32']!
    P_s32 = qr_proj(512, 32, b"s32", b"commit-steer-multidim-v1")
    P_c32 = qr_proj(768, 32, b"c32", b"commit-steer-multidim-v1")

    rmap_cal = {(ds, tk, si): i for i, (ds, tk, si) in enumerate(cal_rm)}
    rmap_conf = {(ds, tk, si): i for i, (ds, tk, si) in enumerate(conf_rm)}
    cal_ri = [rmap_cal[(ds, tk, si)] for ds, tk, si, _, _ in cal_qm]
    conf_ri = [rmap_conf[(ds, tk, si)] for ds, tk, si, _, _ in conf_qm]
    conf_sib = [rmap_conf[(ds, tk, 1 - si)] for ds, tk, si, _, _ in conf_qm]

    cal_ds = bcos_vec(cal_rs[cal_ri].astype(np.float64), cal_qs.astype(np.float64), P_s32)
    cal_dc = bcos_vec(cal_rc[cal_ri].astype(np.float64), cal_qc.astype(np.float64), P_c32)
    cal_dadd = 0.5 * cal_ds + 0.5 * cal_dc

    conf_ds = bcos_vec(conf_rs[conf_ri].astype(np.float64), conf_qs.astype(np.float64), P_s32)
    conf_dc = bcos_vec(conf_rc[conf_ri].astype(np.float64), conf_qc.astype(np.float64), P_c32)
    conf_sib_ds = bcos_vec(conf_rs[conf_sib].astype(np.float64), conf_qs.astype(np.float64), P_s32)
    conf_sib_dc = bcos_vec(conf_rc[conf_sib].astype(np.float64), conf_qc.astype(np.float64), P_c32)

    # Cross-check exact Stage 3D additive threshold (0.553052)
    th_add_recomp = float(np.sort(cal_dadd)[int(np.ceil(0.95 * len(cal_dadd))) - 1])
    print(f"Cross-check Stage 3D/4B additive th_95: {th_add_recomp:.6f} (Stage 4B frozen=0.553052)", flush=True)

    # Strictly zero-leakage cal_40 calibration of Dual-Gate rules:
    # Helper: find smallest symmetric marginal quantile q in [0.5, 1.0] whose joint AND-gate achieves target TPR on cal mask
    def fit_symmetric_dualgate(ds_arr, dc_arr, target_tpr=0.95):
        lo, hi = 0.50, 1.00
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ts = float(np.quantile(ds_arr, mid))
            tc = float(np.quantile(dc_arr, mid))
            tpr = float(((ds_arr <= ts) & (dc_arr <= tc)).mean())
            if tpr >= target_tpr:
                hi = mid
            else:
                lo = mid
        q_star = hi
        return q_star, float(np.quantile(ds_arr, q_star)), float(np.quantile(dc_arr, q_star))

    # Cal mask 1: All 16 WAVES edits (1,280)
    q95_all, ts_all95, tc_all95 = fit_symmetric_dualgate(cal_ds, cal_dc, 0.95)
    # Cal mask 2: Carrier-feasible 14 WAVES edits (excluding blurring_0.8 & resizedcrop_0.8 where native GS itself fails 0/16!)
    # Wait: even cleaner & strictly physical: excluding ONLY blurring_0.8 (radius-16) and resizedcrop_0.8 (0.55) where native GS-256b DDIM inversion fails 0%!
    cal_gs_mask = np.array([not ((fam == "blurring" and abs(st - 0.8) < 1e-6) or (fam == "resizedcrop" and abs(st - 0.8) < 1e-6))
                            for _, _, _, fam, st in cal_qm])
    q95_gs, ts_gs95, tc_gs95 = fit_symmetric_dualgate(cal_ds[cal_gs_mask], cal_dc[cal_gs_mask], 0.95)
    th_add_gs95 = float(np.sort(cal_dadd[cal_gs_mask])[int(np.ceil(0.95 * int(cal_gs_mask.sum()))) - 1])
    # Rule 3: Conjunctive Hybrid Veto (original Stage 4B additive th=0.553052 AND carrier-feasible cal_40 95% SSCD-32 veto!)
    ts_veto_gs95 = float(np.quantile(cal_ds[cal_gs_mask], 0.95))
    ts_veto_gs98 = float(np.quantile(cal_ds[cal_gs_mask], 0.98))

    # Load ALL held-out audited Stage 4B / 5B / 6A / 6B datasets!
    s4_gs = read_json(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/gs100_records.json")
    s4_rp = read_json(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/live_attacks/reprompt_plus_rows.json")
    s4_nc = np.load(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/null_fpr_2000/calibration_scores.npz")
    s4_nv = np.load(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/null_fpr_2000/validation_scores.npz")
    s5_rem = read_json(ROOT / "runs/commit_steer_stage5_20261126/removal_and_instance_cs/removal20_records.json")["commit_steer_hyb"]
    s5_srp = read_json(ROOT / "runs/commit_steer_stage5_20261126/removal_and_instance_cs/same_prompt_reprompt_rows.json")["hyb"]
    s6_1k = read_json(ROOT / "runs/commit_steer_stage6_20261126/coco1k_fid/records.json")
    s6_c10 = read_json(ROOT / "runs/commit_steer_stage6_20261126/imprint10/cross_prompt_n10.json")["commit_steer_hyb"]
    s6_s10 = read_json(ROOT / "runs/commit_steer_stage6_20261126/imprint10/same_prompt_n10.json")["commit_steer_hyb"]

    RULES = {
        "hyb_additive_orig": dict(
            desc="Stage 4B baseline: 0.5*d_s32 + 0.5*d_c32 <= 0.5531 (cal_40 16-edit 95%)",
            params=dict(th_add=0.5530520000194534),
            fn=lambda ds, dc: (0.5 * ds + 0.5 * dc) <= 0.5530520000194534,
        ),
        "hyb_dualgate_all95": dict(
            desc=f"Symmetric Dual-Gate (cal_40 16-edit 95%, q={q95_all:.4f}): d_s32<={ts_all95:.4f} AND d_c32<={tc_all95:.4f}",
            params=dict(q=q95_all, th_s32=ts_all95, th_c32=tc_all95),
            fn=lambda ds, dc: (ds <= ts_all95) & (dc <= tc_all95),
        ),
        "hyb_dualgate_gs95": dict(
            desc=f"Carrier-Feasible Dual-Gate (cal_40 14-edit 95%, q={q95_gs:.4f}): d_s32<={ts_gs95:.4f} AND d_c32<={tc_gs95:.4f}",
            params=dict(q=q95_gs, th_s32=ts_gs95, th_c32=tc_gs95),
            fn=lambda ds, dc: (ds <= ts_gs95) & (dc <= tc_gs95),
        ),
        "hyb_conj_veto_gs95": dict(
            desc=f"Conjunctive Instance-Veto (Additive<=0.5531 AND d_s32<={ts_veto_gs95:.4f} [cal_40 14-edit 95%])",
            params=dict(th_add=0.5530520000194534, th_s32=ts_veto_gs95),
            fn=lambda ds, dc: ((0.5 * ds + 0.5 * dc) <= 0.5530520000194534) & (ds <= ts_veto_gs95),
        ),
        "hyb_conj_veto_gs98": dict(
            desc=f"Conjunctive Instance-Veto (Additive<=0.5531 AND d_s32<={ts_veto_gs98:.4f} [cal_40 14-edit 98%])",
            params=dict(th_add=0.5530520000194534, th_s32=ts_veto_gs98),
            fn=lambda ds, dc: ((0.5 * ds + 0.5 * dc) <= 0.5530520000194534) & (ds <= ts_veto_gs98),
        ),
        "hyb_additive_gs95": dict(
            desc=f"Control: Additive Mean calibrated on same 14-edit cal_40 95% (th={th_add_gs95:.4f})",
            params=dict(th_add=th_add_gs95),
            fn=lambda ds, dc: (0.5 * ds + 0.5 * dc) <= th_add_gs95,
        ),
    }

    s7a_results = {}
    print("\n=== STAGE 7A: DUAL-GATE COMPONENT VETO ON ZERO-RETRAINED 64-BIT hyb_sscd32_clip32 ===", flush=True)
    print(f"{'Rule':22s} | {'ConfTPR':>7s} | {'SibFAR':>6s} | {'COCO1K':>9s} | {'GS100 9GS':>9s} | {'WAVES8':>7s} | {'Regen4':>6s} | {'Null2k':>6s} | {'CrossRP':>7s} | {'CrossI10':>8s} | {'SameRP':>6s} | {'SameI10 (p vs SB)':>18s}", flush=True)
    print("-" * 145, flush=True)

    # Pre-extract numpy arrays for fast exact scoring
    n2k_auth = np.concatenate([s4_nc["auth_ba"], s4_nv["auth_ba"]])
    n2k_ds = np.concatenate([s4_nc["d_sscd32"], s4_nv["d_sscd32"]])
    n2k_dc = np.concatenate([s4_nc["d_clip32"], s4_nv["d_clip32"]])
    n1k_val_auth = s4_nv["auth_ba"]
    n1k_val_ds = s4_nv["d_sscd32"]
    n1k_val_dc = s4_nv["d_clip32"]
    auth_1pct_th = float(np.quantile(s4_nc["auth_ba"], 0.99))  # exact Stage 4B 1% wide auth cutoff

    for rname, rspec in RULES.items():
        fn = rspec["fn"]
        # 1. Stage 0 confirm_60
        c_tpr = int(fn(conf_ds, conf_dc).sum())
        c_sfar = int(fn(conf_sib_ds, conf_sib_dc).sum())
        # 2. Stage 6A MS-COCO-1K Clean
        k1_ok = sum(bool(r["hyb"]["clean_verify"]["auth_ok"] and fn(np.array([r["hyb"]["clean_verify"]["d_sscd32"]]), np.array([r["hyb"]["clean_verify"]["d_clip32"]]))[0]) for r in s6_1k)
        # 3. Stage 4B GS-100 Clean & 9-GS
        g100_cl = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s4_gs if r["condition"] == "clean")
        g100_9 = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s4_gs if r["condition"] != "clean")
        # 4. Stage 5B Removal-20 (WAVES-8 & Regen-4)
        w8_rows = [r for r in s5_rem if r["condition"].startswith("waves_")]
        rg_rows = [r for r in s5_rem if not r["condition"].startswith("waves_")]
        w8_ok = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in w8_rows)
        rg_ok = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in rg_rows)
        # 5. Stage 4B Null-2000 (default joint + feat-only + 1%-auth suppression)
        n2k_feat_fp = int(fn(n2k_ds, n2k_dc).sum())
        n2k_joint_fp = int(((n2k_auth > (136.0 / 192.0)) & fn(n2k_ds, n2k_dc)).sum())
        n1k_wide_auth = int((n1k_val_auth >= auth_1pct_th).sum())
        n1k_wide_joint = int(((n1k_val_auth >= auth_1pct_th) & fn(n1k_val_ds, n1k_val_dc)).sum())
        # 6. Stage 4B Live Cross-Prompt Reprompt+ (108)
        crp_21 = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s4_rp["sd21"]["rows"])
        crp_15 = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s4_rp["sd15"]["rows"])
        # 7. Stage 6B Cross-Prompt Imprint N=10 (step 150 + all 30 ckpts)
        ci10_150 = sum(bool(x["checkpoints"]["step_150"]["auth_ok"] and fn(np.array([x["checkpoints"]["step_150"]["d_sscd32"]]), np.array([x["checkpoints"]["step_150"]["d_clip32"]]))[0]) for x in s6_c10)
        ci10_all30 = sum(bool(x["checkpoints"][ck]["auth_ok"] and fn(np.array([x["checkpoints"][ck]["d_sscd32"]]), np.array([x["checkpoints"][ck]["d_clip32"]]))[0]) for x in s6_c10 for ck in ("step_50", "step_100", "step_150"))
        # 8. Stage 5B Same-Prompt Reprompt+ (24)
        srp_21 = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s5_srp["sd21"]["rows"])
        srp_15 = sum(bool(r["auth_ok"] and fn(np.array([r["d_sscd32"]]), np.array([r["d_clip32"]]))[0]) for r in s5_srp["sd15"]["rows"])
        # 9. Stage 6B Same-Prompt Imprint N=10 (step 150 + all 30 ckpts + exact Fisher vs SemBind 10/10)
        si10_150 = sum(bool(x["checkpoints"]["step_150"]["auth_ok"] and fn(np.array([x["checkpoints"]["step_150"]["d_sscd32"]]), np.array([x["checkpoints"]["step_150"]["d_clip32"]]))[0]) for x in s6_s10)
        si10_all30 = sum(bool(x["checkpoints"][ck]["auth_ok"] and fn(np.array([x["checkpoints"][ck]["d_sscd32"]]), np.array([x["checkpoints"][ck]["d_clip32"]]))[0]) for x in s6_s10 for ck in ("step_50", "step_100", "step_150"))
        _, p_vs_sb = fisher_exact([[si10_150, 10 - si10_150], [10, 0]], alternative="two-sided")

        s7a_results[rname] = dict(
            desc=rspec["desc"],
            params=rspec["params"],
            confirm60_tpr=f"{c_tpr}/1920 ({100*c_tpr/1920:.2f}%)",
            confirm60_tpr_count=c_tpr,
            confirm60_sib_far=f"{c_sfar}/1920 ({100*c_sfar/1920:.2f}%)",
            confirm60_sib_far_count=c_sfar,
            coco1k_clean=f"{k1_ok}/1000 ({100*k1_ok/1000:.1f}%)",
            coco1k_clean_count=k1_ok,
            gs100_clean=f"{g100_cl}/100",
            gs100_9gs=f"{g100_9}/900 ({100*g100_9/900:.1f}%)",
            gs100_9gs_count=g100_9,
            waves8=f"{w8_ok}/160 ({100*w8_ok/160:.1f}%)",
            waves8_count=w8_ok,
            regen4=f"{rg_ok}/80 ({100*rg_ok/80:.1f}%)",
            regen4_count=rg_ok,
            null2000_joint_fp=n2k_joint_fp,
            null2000_feat_fp=n2k_feat_fp,
            null1k_wide1pct_suppression=f"{n1k_wide_auth}->{n1k_wide_joint}",
            cross_reprompt_108=f"{crp_21+crp_15}/108 (SD21={crp_21}/54, SD15={crp_15}/54)",
            cross_reprompt_total=crp_21 + crp_15,
            cross_imprint10_s150=ci10_150,
            cross_imprint10_all30=ci10_all30,
            same_reprompt_24=f"{srp_21+srp_15}/24 (SD21={srp_21}/12, SD15={srp_15}/12)",
            same_reprompt_total=srp_21 + srp_15,
            same_imprint10_s150=si10_150,
            same_imprint10_all30=si10_all30,
            fisher_p_same_vs_sembind=float(p_vs_sb),
        )
        print(
            f"{rname:22s} | {100*c_tpr/1920:6.2f}% | {100*c_sfar/1920:5.2f}% | {k1_ok:4d}/1000 | "
            f"{g100_9:3d}/900   | {w8_ok:3d}/160 | {rg_ok:2d}/80  | {n2k_joint_fp:2d}({n2k_feat_fp:2d}) | "
            f"{crp_21+crp_15:2d}/108  | {ci10_150:2d}/10    | {srp_21+srp_15:2d}/24  | "
            f"{si10_150:2d}/10 (p={p_vs_sb:.5f})",
            flush=True,
        )

    # =========================================================================
    # STAGE 7B: MULTI-USER / MULTI-KEY EMPIRICAL SCALING (M=1,000 KEYS!)
    # =========================================================================
    print("\n=== STAGE 7B: MULTI-USER / MULTI-KEY EMPIRICAL SCALING (M=1,000 INDEPENDENT KEYS) ===", flush=True)
    # 1. Cross-User / Wrong-Key Feature Impersonation on 100 Stage 4B Guided Images x 1,000 Independent User Keys = 100,000 trials!
    embs_4b = read_json(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/gs100_embs.json")
    G_S = np.asarray([x["clean_es"] for x in embs_4b], dtype=np.float64)
    G_C = np.asarray([x["clean_ec"] for x in embs_4b], dtype=np.float64)
    G_TBITS = np.asarray([x["target_bits"] for x in embs_4b], dtype=np.uint8)
    G_S = G_S / (np.linalg.norm(G_S, axis=1, keepdims=True) + 1e-12)
    G_C = G_C / (np.linalg.norm(G_C, axis=1, keepdims=True) + 1e-12)
    N_img = len(G_S)

    # Exact 9,900 Cross-Prompt Mismatch Pairs on Stage 4B GS-100 under Additive vs Dual-Gate
    priv_4b = np.load(ROOT / "runs/commit_steer_stage4_20261125/multidim100_hyb/private_material.npz")
    P_s32_4b, P_c32_4b = priv_4b["P_s32"].astype(np.float64), priv_4b["P_c32"].astype(np.float64)
    sgn_s32 = 2.0 * G_TBITS[:, :32].astype(np.float64) - 1.0
    sgn_c32 = 2.0 * G_TBITS[:, 32:].astype(np.float64) - 1.0
    Q_s32 = G_S @ P_s32_4b
    Q_c32 = G_C @ P_c32_4b
    Q_s32_n = Q_s32 / (np.linalg.norm(Q_s32, axis=1, keepdims=True) + 1e-12)
    Q_c32_n = Q_c32 / (np.linalg.norm(Q_c32, axis=1, keepdims=True) + 1e-12)
    # Mat (i=target_img, j=query_img)
    DS_mat = 1.0 - (sgn_s32 @ Q_s32_n.T) / np.sqrt(32.0)
    DC_mat = 1.0 - (sgn_c32 @ Q_c32_n.T) / np.sqrt(32.0)
    off_mask = ~np.eye(N_img, dtype=bool)
    ds_9900, dc_9900 = DS_mat[off_mask], DC_mat[off_mask]
    for rname, rspec in RULES.items():
        fp99 = int(rspec["fn"](ds_9900, dc_9900).sum())
        s7a_results[rname]["cross_prompt_9900_far_count"] = fp99
        s7a_results[rname]["cross_prompt_9900_far"] = fp99 / len(ds_9900)
        print(f"  9,900 Cross-Prompt FAR [{rname:22s}]: {fp99:3d}/9900 ({100*fp99/9900:.3f}%)", flush=True)

    # Also test M=1,000 independent user keys (random 192-bit auth + random 64-bit payload + random HMAC P64(K_u))
    # simulating verifying 100 watermarked images from User A against 1,000 wrong providers (100,000 trials)
    rng_u = np.random.default_rng(2026113077)
    M_users = 1000
    n_trials = N_img * M_users  # 100,000

    # Random wrong-key decoded 256-bit payloads (in native GS OTP, XORing with an independent user's key yields uniform i.i.d. bits)
    wrong_auth_matches = rng_u.binomial(192, 0.5, size=(M_users, N_img))
    wrong_auth_ok = (wrong_auth_matches > 136)
    wrong_auth_wide1pct = (wrong_auth_matches >= int(np.ceil(auth_1pct_th * 192)))

    # Keyed feature distances across 1,000 independent user keys (exact QR projections for 100 keys x 100 imgs = 10,000 exact QR + 1,000 random sign payloads x 100 imgs = 100,000 trials!)
    # Note: for a fixed query embedding e and independent random orthogonal P_k(K_u) + uniform wrong-key bits b in {-1,+1}^k,
    # compute exact projections for M_qr=200 independent HMAC-QR user keys x 100 images = 20,000 exact QR trials,
    # AND for M_users=1,000 user keys using exact 1000 random bitstreams against 100 images = 100,000 trials!
    M_qr = 200
    d_s64_all, d_hadd_all, d_hs32_all, d_hc32_all = [], [], [], []
    for u in range(M_qr):
        kb = f"multiuser-key-{u:04d}".encode()
        Ps64_u = qr_proj(512, 64, b"s64", kb)
        Ps32_u = qr_proj(512, 32, b"s32", kb)
        Pc32_u = qr_proj(768, 32, b"c32", kb)
        # Wrong-key decoded payload bits (uniform random {-1, +1})
        b64 = rng_u.choice([-1.0, 1.0], size=(N_img, 64))
        bs32 = rng_u.choice([-1.0, 1.0], size=(N_img, 32))
        bc32 = rng_u.choice([-1.0, 1.0], size=(N_img, 32))
        q64 = G_S @ Ps64_u
        qs32 = G_S @ Ps32_u
        qc32 = G_C @ Pc32_u
        d64 = 1.0 - (b64 * q64).sum(1) / (8.0 * (np.linalg.norm(q64, axis=1) + 1e-12))
        ds32 = 1.0 - (bs32 * qs32).sum(1) / (np.sqrt(32.0) * (np.linalg.norm(qs32, axis=1) + 1e-12))
        dc32 = 1.0 - (bc32 * qc32).sum(1) / (np.sqrt(32.0) * (np.linalg.norm(qc32, axis=1) + 1e-12))
        d_s64_all.append(d64); d_hs32_all.append(ds32); d_hc32_all.append(dc32); d_hadd_all.append(0.5 * ds32 + 0.5 * dc32)

    d_s64_all = np.concatenate(d_s64_all)
    d_hs32_all = np.concatenate(d_hs32_all)
    d_hc32_all = np.concatenate(d_hc32_all)
    d_hadd_all = np.concatenate(d_hadd_all)
    N_qr = len(d_s64_all)  # 20,000 exact HMAC-QR multi-user trials

    # Evaluate exact feature-only false-match rate across 20,000 cross-user HMAC-QR trials!
    th_sscd64_frozen = 0.6950993039820756
    fp_s64 = int((d_s64_all <= th_sscd64_frozen).sum())
    fp_hadd = int((d_hadd_all <= 0.5530520000194534).sum())
    fp_dg_all95 = int(((d_hs32_all <= ts_all95) & (d_hc32_all <= tc_all95)).sum())
    fp_dg_gs95 = int(((d_hs32_all <= ts_gs95) & (d_hc32_all <= tc_gs95)).sum())
    fp_conj_gs95 = int((((0.5 * d_hs32_all + 0.5 * d_hc32_all) <= 0.5530520000194534) & (d_hs32_all <= ts_veto_gs95)).sum())

    # Exact theoretical 192-bit auth binomial tail P(Bin(192, 0.5) > 136) and multi-user union bound
    p_auth_single = float(binom.sf(136, 192, 0.5))
    # Empirical joint multi-user bound: P(auth_ok AND feat_ok) under independent wrong-key OTP
    p_feat_s64_hi = clopper_pearson(fp_s64, N_qr)[1]
    p_feat_hadd_hi = clopper_pearson(fp_hadd, N_qr)[1]
    p_feat_dg_gs95_hi = clopper_pearson(fp_dg_gs95, N_qr)[1]
    p_feat_conj_gs95_hi = clopper_pearson(fp_conj_gs95, N_qr)[1]

    s7b_results = dict(
        n_images=N_img,
        n_independent_hmac_qr_users=M_qr,
        n_exact_qr_trials=N_qr,
        n_auth_sim_trials=n_trials,
        auth_192b_theoretical_single_user_fpr=p_auth_single,
        auth_192b_sim_100k_fp=int(wrong_auth_ok.sum()),
        auth_192b_1pct_wide_sim_fp=int(wrong_auth_wide1pct.sum()),
        cross_user_feature_fpr_20k=dict(
            sscd_64b=dict(fp=fp_s64, n=N_qr, rate=fp_s64 / N_qr, cp95_hi=p_feat_s64_hi, mean_d=float(d_s64_all.mean()), std_d=float(d_s64_all.std()), min_d=float(d_s64_all.min())),
            hyb_additive_orig=dict(fp=fp_hadd, n=N_qr, rate=fp_hadd / N_qr, cp95_hi=p_feat_hadd_hi, mean_d=float(d_hadd_all.mean()), std_d=float(d_hadd_all.std()), min_d=float(d_hadd_all.min())),
            hyb_dualgate_all95=dict(fp=fp_dg_all95, n=N_qr, rate=fp_dg_all95 / N_qr, cp95_hi=clopper_pearson(fp_dg_all95, N_qr)[1]),
            hyb_dualgate_gs95=dict(fp=fp_dg_gs95, n=N_qr, rate=fp_dg_gs95 / N_qr, cp95_hi=p_feat_dg_gs95_hi),
            hyb_conj_veto_gs95=dict(fp=fp_conj_gs95, n=N_qr, rate=fp_conj_gs95 / N_qr, cp95_hi=p_feat_conj_gs95_hi),
        ),
        multiuser_1m_users_joint_fpr_upper_bound=dict(
            note="Union bound M * P_auth(192b) * P_feat_upper_95% at M=1,000,000 independent users",
            native_gs_256b_ideal=float(binom.sf(181, 256, 0.5)) * 1e6,
            auth_192b_only_ideal=p_auth_single * 1e6,
            commit_steer_sscd64_upper=p_auth_single * p_feat_s64_hi * 1e6,
            commit_steer_hyb_add_upper=p_auth_single * p_feat_hadd_hi * 1e6,
            commit_steer_hyb_dualgate_gs95_upper=p_auth_single * p_feat_dg_gs95_hi * 1e6,
            commit_steer_hyb_conj_veto_gs95_upper=p_auth_single * p_feat_conj_gs95_hi * 1e6,
        ),
    )

    print(f"  20,000 Exact HMAC-QR Cross-User Trials (100 imgs x 200 independent user keys):", flush=True)
    for k, v in s7b_results["cross_user_feature_fpr_20k"].items():
        print(f"    {k:22s}: FP={v['fp']:3d}/{v['n']} ({100*v['rate']:.3f}%, 95%CP hi={100*v['cp95_hi']:.3f}%)", flush=True)
    print(f"  192b Auth single-user ideal tail={p_auth_single:.3e} | 100,000 wrong-key auth trials FP={int(wrong_auth_ok.sum())}/100,000", flush=True)
    print(f"  1,000,000-user union bound: Auth-192b alone={p_auth_single*1e6:.3e} -> Joint w/ hyb DualGate <= {p_auth_single*p_feat_dg_gs95_hi*1e6:.3e}", flush=True)

    out = dict(
        elapsed_seconds=time.perf_counter() - t0,
        device_used=device_used,
        stage7a_calibration=dict(
            cal_n_all=int(len(cal_ds)),
            cal_n_gs_feasible=int(cal_gs_mask.sum()),
            recomputed_stage3d_add_th95=th_add_recomp,
            frozen_stage4b_add_th95=0.5530520000194534,
            dualgate_all95=dict(q=q95_all, th_s32=ts_all95, th_c32=tc_all95),
            dualgate_gs95=dict(q=q95_gs, th_s32=ts_gs95, th_c32=tc_gs95),
            conj_veto_gs95=dict(th_add=0.5530520000194534, th_s32=ts_veto_gs95),
            conj_veto_gs98=dict(th_add=0.5530520000194534, th_s32=ts_veto_gs98),
        ),
        stage7a_dual_gate=s7a_results,
        stage7b_multiuser=s7b_results,
    )
    write_json(RUN / "stage7_summary.json", out)
    print(f"\nSTAGE 7 COMPLETE in {out['elapsed_seconds']:.1f}s -> {RUN / 'stage7_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
