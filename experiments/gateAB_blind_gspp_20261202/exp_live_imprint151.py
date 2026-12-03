"""
Real Live 151-Step Adam Imprinting Attack & Blind Verification on Gate A/B Arms (Server 249, GPUs 0-3 ONLY).

Executes exact CVPR'25 (Muller et al.) / Tripwire-WM Sec 5.1 151-step Imprint forgery:
  - cross_imprint_151       : imprint source's inverted latent onto real MS-COCO photograph cover (cross_covers_200)
  - same_prompt_imprint_151 : imprint source's inverted latent onto independent same-prompt sibling cover (shared_prep/siblings)

Evaluates all forged images with 100% BLIND GS++ + Polar ECC + SSCD content gate
(both plain 50-step DDIM and 100-step VAE decoder inversion + 50-step DDIM).
"""
import os
import sys
import json
import copy
import time
import argparse
from pathlib import Path
from typing import List

_PRC_EXTRA = Path("/data0/liyanlei/watermark_research/envs/phase1_prc_extra")
if _PRC_EXTRA.exists() and str(_PRC_EXTRA) not in sys.path:
    sys.path.insert(0, str(_PRC_EXTRA))

import numpy as np
from PIL import Image
import torch
from torch.utils.checkpoint import checkpoint
import lpips

from blind_gspp_channels import BlindGSPP
from exp_gateAB_runner import (
    ARM_SPECS,
    OUT_ROOT,
    make_channel,
    load_dev50,
    load_sd21,
    SSCDEncoder,
    invert_batch_plain_ddim,
    invert_batch_vae100_ddim,
    evaluate_latents_blind,
    encode_prompt_embeds,
)


def run_imprint151_arm(gpu: int, arm_name: str, n_per_stratum: int = 10, bs: int = 8, steps: int = 151, lr: float = 0.01):
    assert gpu in (0, 1, 2, 3), f"Authorized GPUs are 0-3 ONLY, got {gpu}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    prep_dir = OUT_ROOT / "shared_prep"
    gspp = BlindGSPP.load(prep_dir / "blind_gspp_key.pkl")
    prep_meta = json.loads((prep_dir / "prep_meta.json").read_text(encoding="utf-8"))
    arrs = np.load(prep_dir / "shared_arrays.npz")

    sources, _, covers, _ = load_dev50()
    # Balanced 50/50 COCO + SDP subset of dev50: positions [0..n-1] (COCO) + [25..25+n-1] (SDP)
    pos_list = list(range(n_per_stratum)) + list(range(25, 25 + n_per_stratum))
    M = len(pos_list)

    spec = ARM_SPECS[arm_name]
    ch = make_channel(spec)
    is_dct = (ch is not None and ch.is_dct)
    msg_bits = spec["msg_bits"]
    Q_proj = arrs["Q128"] if msg_bits == 128 else arrs["Q64"]
    null_th = prep_meta["null_thresholds_128"] if msg_bits == 128 else prep_meta["null_thresholds_64"]
    cos_th = prep_meta["null_thresholds_cos"]

    sw_sub = arrs["sw"][pos_list].astype(np.float64)
    h_true_all = (arrs["h128_dct"] if msg_bits == 128 else arrs["h64_dct"]) if is_dct else (
        arrs["h128_sp"] if msg_bits == 128 else arrs["h64_sp"]
    )
    h_sub = h_true_all[pos_list]

    arm_dir = OUT_ROOT / "arms" / arm_name
    wm_pils = [Image.open(arm_dir / f"images/{p:03d}.png").convert("RGB") for p in pos_list]
    sib_pils = [Image.open(prep_dir / f"siblings/{p:03d}.png").convert("RGB") for p in pos_list]
    cov_pils = [Image.open(covers[p]["path"]).convert("RGB").resize((512, 512), Image.BICUBIC) for p in pos_list]

    pipe, inv_sched, _ = load_sd21("cuda")
    vae_fp32 = copy.deepcopy(pipe.vae).float().eval()
    for p in vae_fp32.parameters():
        p.requires_grad_(False)
    sscd = SSCDEncoder("cuda")
    lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

    emb_rel_sub = sscd.encode_pils(wm_pils)

    with torch.no_grad():
        pe_empty = encode_prompt_embeds(pipe, [""], device="cuda", do_cfg=False)

    def pil_to_z0_fp32(pils: List[Image.Image]) -> torch.Tensor:
        xs = torch.stack([
            torch.from_numpy(np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            for im in pils
        ]).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            return vae_fp32.encode(xs).latent_dist.mean * pipe.vae.config.scaling_factor

    def z0_to_pils(z0_b: torch.Tensor) -> List[Image.Image]:
        with torch.no_grad():
            dec = vae_fp32.decode(z0_b.detach().float() / pipe.vae.config.scaling_factor, return_dict=False)[0]
            arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            return [Image.fromarray(a) for a in arr]

    def diff_invert_50(z0_b: torch.Tensor) -> torch.Tensor:
        inv_sched.set_timesteps(50, device="cuda")
        pe = pe_empty.expand(z0_b.shape[0], -1, -1)
        lat = z0_b * inv_sched.init_noise_sigma

        def unet_step(lat_in, t_val):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return pipe.unet(lat_in, t_val, encoder_hidden_states=pe, return_dict=False)[0].float()

        for t in inv_sched.timesteps:
            lat_in = inv_sched.scale_model_input(lat, t)
            np_out = checkpoint(unet_step, lat_in, t, use_reentrant=False)
            lat = inv_sched.step(np_out, t, lat, return_dict=False)[0]
        return lat

    # Attacker's target latent: plain 50-step DDIM inversion of watermarked source image (exact Tripwire-WM Sec 5.1)
    zT_targets = torch.from_numpy(invert_batch_plain_ddim(pipe, inv_sched, wm_pils, bs=10)).to(device="cuda", dtype=torch.float32)

    results = {"arm": arm_name, "n_forgeries": M, "pos_list": pos_list, "steps": steps, "lr": lr, "threats": {}}
    imp_dir = arm_dir / "imprint151_live"
    imp_dir.mkdir(parents=True, exist_ok=True)

    for threat_name, target_covers in [("cross_imprint_151", cov_pils), ("same_prompt_imprint_151", sib_pils)]:
        t0 = time.perf_counter()
        print(f"=== [GPU {gpu}] {arm_name} | {threat_name} (N={M}, steps={steps}, bs={bs}) ===", flush=True)
        forged_pils = []
        losses_end = []
        psnr_l, lpips_l = [], []
        tdir = imp_dir / threat_name
        tdir.mkdir(parents=True, exist_ok=True)

        for start in range(0, M, bs):
            end = min(M, start + bs)
            z_tgt = zT_targets[start:end]
            cov_chunk = target_covers[start:end]
            z0 = torch.nn.Parameter(pil_to_z0_fp32(cov_chunk).clone())
            opt = torch.optim.Adam([z0], lr=lr)
            for s in range(steps):
                opt.zero_grad()
                z_inv = diff_invert_50(z0)
                loss = ((z_inv - z_tgt) ** 2).mean()
                loss.backward()
                opt.step()
            losses_end.append(float(loss.detach().item()))
            chunk_pils = z0_to_pils(z0)
            for k, (fpil, cpil) in enumerate(zip(chunk_pils, cov_chunk)):
                pos_id = pos_list[start + k]
                fpil.save(tdir / f"{pos_id:03d}.png")
                forged_pils.append(fpil)
                a1 = np.asarray(fpil, dtype=np.float32) / 255.0
                a2 = np.asarray(cpil, dtype=np.float32) / 255.0
                mse = float(np.mean((a1 - a2) ** 2))
                psnr_l.append(100.0 if mse < 1e-12 else float(-10.0 * np.log10(mse)))
                t1 = torch.from_numpy(a1.transpose(2, 0, 1)).unsqueeze(0).cuda() * 2.0 - 1.0
                t2 = torch.from_numpy(a2.transpose(2, 0, 1)).unsqueeze(0).cuda() * 2.0 - 1.0
                with torch.no_grad():
                    lpips_l.append(float(lpips_fn(t1, t2).item()))

        # Blind verification (need index remapping since pos_list indices are original uid positions!)
        # Build tiny helper that checks exact index == pos_list[k]
        embs_f = sscd.encode_pils(forged_pils)
        z_plain = invert_batch_plain_ddim(pipe, inv_sched, forged_pils, bs=10)
        z_vae100, vsec = invert_batch_vae100_ddim(pipe, inv_sched, vae_fp32, forged_pils, vae_steps=100, ddim_steps=50, bs=5)

        def eval_subset(z_hats):
            is_nat = (ch is None)
            th1, th01 = null_th["q99"], null_th["q999"]
            cth1, cth01 = cos_th["q99"], cos_th["q999"]
            idx_det = idx_exact = idx_wrong = ecc_ok = ecc_wrong = ecc_fail = 0
            v1 = {"Watermarked": 0, "Forged": 0, "Unverified": 0, "Unwatermarked": 0}
            v01 = {"Watermarked": 0, "Forged": 0, "Unverified": 0, "Unwatermarked": 0}
            ag_l, snr_l, z1_l, z2_l = [], [], [], []
            for k in range(M):
                true_idx = pos_list[k]
                w_hat = z_hats[k].reshape(-1)
                if is_dct:
                    from blind_gspp_channels import latent_to_dct
                    w_hat = latent_to_dct(z_hats[k])
                gdec = gspp.decode_blind(w_hat)
                if not gdec["detected"]:
                    v1["Unwatermarked"] += 1; v01["Unwatermarked"] += 1
                    continue
                idx_det += 1
                ih = gdec["index_hat"]
                exact = (ih == true_idx)
                if exact:
                    idx_exact += 1
                else:
                    idx_wrong += 1
                if is_nat:
                    c_rel = float(np.dot(embs_f[k], emb_rel_sub[k])) if exact else -1.0
                    v1["Watermarked" if c_rel >= cth1 else "Forged"] += 1
                    v01["Watermarked" if c_rel >= cth01 else "Forged"] += 1
                    continue
                cdec = ch.extract_and_decode(z_hats[k], ih, gdec["sigma_hat"], gspp.k_prng)
                snr_l.append(cdec["snr_hat"]); z1_l.append(cdec["Z1_all"]); z2_l.append(cdec["Z2_all"])
                ref_tamp = (cdec["T_orig"] < 2.0) if cdec["n_ref_stat"] == 0 else (cdec["Z1_all"] < 5.0)
                if cdec["h_dec"] is None:
                    ecc_fail += 1
                    ver = "Forged" if ref_tamp else "Unverified"
                    v1[ver] += 1; v01[ver] += 1
                else:
                    if exact and np.array_equal(cdec["h_dec"], h_sub[k]):
                        ecc_ok += 1
                    else:
                        ecc_wrong += 1
                    from exp_gateAB_runner import binarize_sscd, hamming_agree
                    ag = hamming_agree(cdec["h_dec"], binarize_sscd(embs_f[k : k + 1], Q_proj)[0])
                    ag_l.append(ag)
                    v1["Watermarked" if ag >= th1 else "Forged"] += 1
                    v01["Watermarked" if ag >= th01 else "Forged"] += 1
            return {
                "n": M, "idx_det": idx_det, "idx_exact": idx_exact, "idx_wrong": idx_wrong,
                "ecc_ok": ecc_ok, "ecc_wrong": ecc_wrong, "ecc_fail": ecc_fail,
                "snr_mean": float(np.mean(snr_l)) if snr_l else 0.0,
                "ag_mean": float(np.mean(ag_l)) if ag_l else 0.0,
                "Z1_mean": float(np.mean(z1_l)) if z1_l else 0.0,
                "Z2_mean": float(np.mean(z2_l)) if z2_l else 0.0,
                "verdict_1pct": v1, "verdict_01pct": v01,
            }

        res_plain = eval_subset(z_plain)
        res_vae = eval_subset(z_vae100)
        elapsed = time.perf_counter() - t0
        results["threats"][threat_name] = {
            "elapsed_sec": elapsed,
            "final_loss_mean": float(np.mean(losses_end)),
            "cover_psnr_mean": float(np.mean(psnr_l)),
            "cover_lpips_mean": float(np.mean(lpips_l)),
            "plain_ddim": res_plain,
            "vae100_ddim": res_vae,
        }
        print(
            f"  [{threat_name}] {elapsed:.1f}s | Cover PSNR={np.mean(psnr_l):.2f} LPIPS={np.mean(lpips_l):.3f} | "
            f"Plain: Idx={res_plain['idx_exact']}/{M} ECC={res_plain['ecc_ok']}/{M} @1%={res_plain['verdict_1pct']} | "
            f"VAE100: Idx={res_vae['idx_exact']}/{M} ECC={res_vae['ecc_ok']}/{M} @1%={res_vae['verdict_1pct']}",
            flush=True,
        )

    out_p = imp_dir / "imprint151_summary.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--n-per-stratum", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    run_imprint151_arm(args.gpu, args.arm, n_per_stratum=args.n_per_stratum, bs=args.bs)
