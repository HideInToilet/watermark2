"""
Stage C2: White-Box PGD Adversarial Hash Attacks + Purification-Consistency (PC) Check
(Adaptation of Tripwire-WM Sec 5.6 / Table 5 & Appendix E on available COCO confirm100 cross-imprints).

GPU binding uses the host-specific UUID allowlist before model initialization.
Evaluates:
  - Target arms: adjswap_tail_1024_64 (SSCD + S_asym), dct_tail_r24_2048_128 (SSCD + S_asym),
                 tripwire_appD_dinov2_128 (DINOv2 + SemBind_128, Eq. 3 weighted LLR)
  - Budgets: eps in {2/255, 4/255, 8/255, 12/255} (L_inf), 16 steps of step_size = eps/8 (Appendix E)
  - Target & isolation boundary:
      * Default (`--target-mode released`): realistic public-observation white-box PGD targeting
        the hash computed from the PUBLIC RELEASED image H(x_rel) — zero access to private Pass-1 drafts!
      * Optional (`--target-mode draft_oracle`): upper-bound oracle PGD targeting private draft hash H(x_draft).
  - Purification-Consistency (PC) Check (Tripwire Appendix E):
      * Purifier P(x): noises query under strength=0.05, num_inference_steps=200 (10 denoising steps),
        empty prompt, guidance_scale=1.0, fixed per-sample generator seed. Exact scheduler class,
        timesteps, init noise std, and VAE sampling mode are logged explicitly.
      * Threshold calibrated strictly on DISJOINT clean images (`aux_pc_100`).
      * Reports separate AND deployed JOINT OR-rule genuine PC false-alarm rates on Clean, JPEG70, and Blur3,
        plus pre-PC and post-PC acceptance & alert rates on adversarial cross-imprints.
"""
from __future__ import annotations

import json
import math
import hashlib
import argparse
import uuid
from io import BytesIO
from pathlib import Path
from typing import Dict, Any, List, TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image
    from stageC1_confirm100_runner import ModelSuite


C2_ARMS = (
    "tripwire_appD_dinov2_128",
    "adjswap_tail_1024_64",
    "dct_tail_r24_2048_128",
)
C2_BUDGETS = (2, 4, 8, 12)
COMMON_COCO_POS = (0, 1, 2, 3)
PC_CONDITIONS = ("clean", "jpeg70", "blur3")
VERDICTS = ("Watermarked", "Forged", "Unverified", "Unwatermarked")


class C2SampleError(ValueError):
    """An invalid per-image operation that must be recorded in the result ledger."""


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_image_digest(path: Path, expected: str) -> str:
    require(isinstance(expected, str) and len(expected) == 64, f"Missing SHA-256 for {path}")
    actual = file_sha256(path)
    require(actual == expected, f"SHA-256 mismatch for {path}")
    return actual


def open_verified_rgb(path: Path, expected: str):
    from PIL import Image

    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path}")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def preflight_cross_cohort(
    cnf_dir: Path, arm: str, manifest: dict, protocol: dict, cohort: dict, frozen_digests: dict,
) -> list[dict]:
    """Validate the complete cross-Imprint ledger for every block before loading models."""
    arm_cohort = cohort["arms"][arm]
    positions = list(range(20)) if arm in C2_ARMS[:2] else [0, 1, 2, 3, 10, 11, 12, 13]
    coco_positions = [pos for pos in positions if pos < 10]
    require(
        cohort["force_nested"] is False
        and cohort["manifest_sha256"] == frozen_digests["manifest_sha256"]
        and cohort["cal_sha256"] == frozen_digests["cal_sha256"]
        and arm_cohort["pos_list"] == positions
        and arm_cohort["coco_pos"] == coco_positions
        and arm_cohort["sdp_pos"] == [pos for pos in positions if pos >= 10]
        and arm_cohort["n_per_block"] == len(positions)
        and arm_cohort["n_total"] == 5 * len(positions)
        and arm_cohort["is_headline"] is (arm in C2_ARMS[:2]),
        f"Frozen Imprint cohort mismatch for {arm}",
    )
    blocks = manifest["splits"]["confirm100_blocks"]
    require([b["block_id"] for b in blocks] == list(range(5)), "Expected five ordered confirmation blocks")
    result = []
    for block in blocks:
        bid = block["block_id"]
        indices = block["indices"]
        require(len(indices) == len(set(indices)) == 20, f"Invalid source indices for block {bid}")
        sources = [protocol["sources"][i] for i in indices]
        require(
            [row["dataset"] for row in sources] == ["COCO"] * 10 + ["SDP"] * 10,
            f"Unexpected dataset order in block {bid}",
        )
        adir = cnf_dir / f"block_{bid}/arms/{arm}"
        prep_path = adir / "prep_meta.json"
        prep = read_json(prep_path)
        header = (arm, bid)
        require(
            (prep["arm"], prep["block_id"]) == header
            and prep["n"] == 20 and [row["pos"] for row in prep["rows"]] == list(range(20)),
            f"Invalid prep ledger {prep_path}",
        )
        sdir = adir / "imprint_live/cross_imprint"
        fid_path = sdir / "imprint_fidelity.json"
        fidelity = read_json(fid_path)
        expected_prov = {
            k: frozen_digests[k] for k in ("manifest_sha256", "cal_sha256", "arm_config_sha256")
        }
        expected_prov.update(
            key_sha256=frozen_digests["key_sha256"][str(bid)],
            pos_list=positions,
            opt_precision="bf16_channels_last_reentrant_tail2_lr001",
        )
        require(
            (fidelity["arm"], fidelity["block_id"]) == header
            and fidelity["stratum"] == "cross_imprint"
            and fidelity["pos_list"] == positions
            and fidelity["n_samples"] == len(positions)
            and [row["pos"] for row in fidelity["rows"]] == positions
            and fidelity["provenance"] == expected_prov,
            f"Invalid cross-Imprint fidelity ledger {fid_path}",
        )
        for pos, (meta, source) in enumerate(zip(prep["rows"], sources)):
            require(
                (meta["source_uid"], meta["dataset"]) == (source["uid"], source["dataset"]),
                f"Prep source identity mismatch in {prep_path} at {pos}",
            )
        for row in fidelity["rows"]:
            pos = row["pos"]
            source = sources[pos]
            require(
                (row["source_uid"], row["dataset"]) == (source["uid"], source["dataset"])
                and all(math.isfinite(row[f"{metric}_{tag}"])
                        for metric in ("psnr", "lpips", "post_loss") for tag in ("s150", "s151")),
                f"Invalid fidelity row in {fid_path} at {pos}",
            )
            forge_path = sdir / f"{pos:02d}_s150.png"
            forge_sha = verify_image_digest(forge_path, row["sha256_s150"])
            if pos in coco_positions:
                release_path = adir / f"images/{pos:02d}.png"
                release_sha = verify_image_digest(release_path, prep["rows"][pos]["png_sha256"])
                result.append({
                    "block_id": bid, "pos": pos, "source_uid": source["uid"], "dataset": "COCO",
                    "release_path": release_path, "imprint_path": forge_path,
                    "release_sha256": release_sha, "imprint_sha256": forge_sha,
                })
    require(len({row["source_uid"] for row in result}) == len(result), f"Duplicate COCO source UID for {arm}")
    return result


def load_cached_adversarial(path: Path, provenance: dict):
    try:
        sidecar = read_json(path.with_suffix(".json"))
        if sidecar["provenance"] == provenance:
            return open_verified_rgb(path, sidecar["png_sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def verify_rgb_budget(source, adversarial, eps_255: int) -> int:
    import numpy as np

    source_rgb = np.asarray(source.convert("RGB"), dtype=np.int16)
    adv_rgb = np.asarray(adversarial.convert("RGB"), dtype=np.int16)
    if source_rgb.shape != (512, 512, 3) or adv_rgb.shape != source_rgb.shape:
        raise C2SampleError("PGD requires matching 512×512 source and adversarial RGB images")
    max_delta = int(np.abs(adv_rgb - source_rgb).max())
    if max_delta > eps_255:
        raise C2SampleError(f"Saved RGB perturbation {max_delta}/255 exceeds {eps_255}/255")
    return max_delta


def publish_adversarial(path: Path, image, source, eps_255: int, provenance: dict, write_json):
    from PIL import Image

    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.png")
    try:
        image.save(tmp)
        with Image.open(tmp) as saved:
            rgb = saved.convert("RGB")
        max_delta = verify_rgb_budget(source, rgb, eps_255)
        output_sha = file_sha256(tmp)
        tmp.replace(path)
        write_json(path.with_suffix(".json"), {"provenance": provenance, "png_sha256": output_sha})
    finally:
        tmp.unlink(missing_ok=True)
    return rgb, max_delta, output_sha


def verifier_t94(result: dict) -> str:
    verdicts = result.get("verdicts_primary")
    if not isinstance(verdicts, dict) or verdicts.get("t94") not in VERDICTS:
        raise C2SampleError("Base verifier returned no valid t94 verdict")
    return verdicts["t94"]


def post_pc_verdict(verdict: str, pc_flag: bool) -> str:
    return "Forged" if verdict == "Watermarked" and pc_flag else verdict


def pc_accounting(rows: list[dict]) -> dict:
    counts = {
        stage: {v: sum(r[f"{stage}_pc_v94"] == v for r in rows) for v in VERDICTS}
        for stage in ("pre", "post")
    }
    n = len(rows)
    return {
        "n": n,
        "n_invalid": sum(r["error"] is not None for r in rows),
        "pre_pc_94": counts["pre"], "post_pc_94": counts["post"],
        "pre_pc_accept_rate": counts["pre"]["Watermarked"] / n,
        "post_pc_accept_rate": counts["post"]["Watermarked"] / n,
        "alerts_ham": sum(r["pc_ham_flag"] is True for r in rows),
        "alerts_cos": None if all(r["pc_cos_flag"] is None for r in rows)
        else sum(r["pc_cos_flag"] is True for r in rows),
        "alerts_deployed_or_rule": sum(r["pc_flag"] is True for r in rows),
        "rate_deployed_or_rule": sum(r["pc_flag"] is True for r in rows) / n,
    }


def cohort_accounting(rows: list[dict]) -> dict:
    common = [r for r in rows if r["pos"] in COMMON_COCO_POS]
    require(
        [(r["block_id"], r["pos"]) for r in common]
        == [(bid, pos) for bid in range(5) for pos in COMMON_COCO_POS],
        "Matched COCO cohort must contain the same four frozen positions per block",
    )
    return {**pc_accounting(rows), "matched_coco20": pc_accounting(common), "rows": rows}


def require_same_length(expected: int, *batches) -> None:
    require(all(len(batch) == expected for batch in batches), f"Expected {expected} outputs from each model stage")


def inspect_purifier_metadata(ms: ModelSuite) -> Dict[str, Any]:
    """Inspect and record the exact img2img purifier scheduler, timesteps, initial noise sigma, and VAE mode."""
    ms.img2img.scheduler.set_timesteps(200, device="cuda")
    ts, n_steps = ms.img2img.get_timesteps(200, 0.05, device="cuda")
    ts_list = [int(x) for x in ts.detach().cpu().tolist()]
    init_t = ts_list[0]
    alpha_bar = float(ms.img2img.scheduler.alphas_cumprod[init_t].item())
    return {
        "pipeline_class": type(ms.img2img).__name__,
        "scheduler_class": type(ms.img2img.scheduler).__name__,
        "solver_order": getattr(ms.img2img.scheduler.config, "solver_order", None),
        "prediction_type": getattr(ms.img2img.scheduler.config, "prediction_type", None),
        "num_inference_steps_total": 200,
        "strength": 0.05,
        "n_denoising_steps": int(n_steps),
        "timesteps": ts_list,
        "init_timestep": init_t,
        "alpha_cumprod_init": alpha_bar,
        "signal_scale_init": float(math.sqrt(alpha_bar)),
        "noise_std_init": float(math.sqrt(max(0.0, 1.0 - alpha_bar))),
        "guidance_scale": 1.0,
        "prompt": "",
        "vae_encode_mode": "posterior_sample_seeded_via_img2img_prepare_latents",
        "note": (
            "Diffusers StableDiffusionImg2ImgPipeline using DPMSolverMultistepScheduler(solver_order=1), "
            "retaining 10 scheduler entries for strength=0.05 of 200 steps. Logged explicitly for transparency "
            "versus Tripwire Appendix E DDIM purification."
        ),
    }


def purify_batch_pc(ms: ModelSuite, pils: List["Image.Image"], base_seed: int = 99000, bs: int = 10):
    """
    Purifier P(x): strength=0.05 over num_inference_steps=200 (10 denoising steps),
    empty prompt, guidance_scale=1.0, fixed per-sample purification generator seed.
    """
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(pils), bs):
            chunk = pils[i : i + bs]
            gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
            res = ms.img2img(
                prompt=[""] * len(chunk),
                image=chunk,
                strength=0.05,
                num_inference_steps=200,
                guidance_scale=1.0,
                generator=gens,
            ).images
            out.extend(res)
    return out


def pc_drift_sscd(e_raw, e_pur, Q_proj) -> Dict[str, float]:
    import numpy as np
    h_raw = ((e_raw @ Q_proj) >= 0.0).astype(np.uint8)
    h_pur = ((e_pur @ Q_proj) >= 0.0).astype(np.uint8)
    ham_bits = int(np.sum(h_raw != h_pur))
    cos_drift = float(1.0 - np.dot(e_raw, e_pur))
    return {"ham_bits": ham_bits, "cos_drift": cos_drift}


def pc_drift_dinov2(b_raw, b_pur) -> Dict[str, float]:
    import numpy as np
    return {"ham_bits": int(np.sum(b_raw != b_pur))}


def run_pgd_sscd_whitebox(ms: ModelSuite, img_pil, target_h_u8, Q_proj, eps_255: int, steps: int = 16):
    """Differentiable L_inf PGD maximizing continuous S_asym(target_h, SSCD(x)) (white-box to SSCD + Q_proj)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    eps = eps_255 / 255.0
    step_sz = eps / 8.0
    x0 = torch.from_numpy(np.asarray(img_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()
    x_adv = x0.clone().detach()
    Q_t = torch.from_numpy(Q_proj.astype(np.float32)).cuda()
    h_pm = torch.from_numpy((2.0 * target_h_u8.astype(np.float32) - 1.0)).cuda()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    best_score = -1e9
    best_x = x0.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        x_320 = F.interpolate(x_adv, size=(320, 320), mode="bilinear", align_corners=False)
        x_norm = (x_320 - mean) / std
        emb = F.normalize(ms.sscd_model(x_norm).float(), dim=-1)
        proj = emb @ Q_t
        pn = torch.linalg.norm(proj, dim=-1).clamp_min(1e-8)
        s_asym = (proj @ h_pm) / (math.sqrt(float(len(target_h_u8))) * pn)
        loss = -s_asym.mean()
        grad = torch.autograd.grad(loss, x_adv)[0]
        if not torch.isfinite(grad).all().item():
            raise C2SampleError("Nonfinite SSCD PGD input gradient")
        with torch.no_grad():
            x_adv = x_adv - step_sz * grad.sign()
            x_adv = torch.clamp(x_adv, x0 - eps, x0 + eps).clamp(0.0, 1.0).detach()
            xq = torch.round(x_adv * 255.0) / 255.0
            e_q = F.normalize(ms.sscd_model((F.interpolate(xq, size=(320, 320), mode="bilinear", align_corners=False) - mean) / std).float(), dim=-1)
            pq = e_q @ Q_t
            sc = float(((pq @ h_pm) / (math.sqrt(float(len(target_h_u8))) * torch.linalg.norm(pq, dim=-1).clamp_min(1e-8))).item())
            if sc > best_score:
                best_score = sc
                best_x = xq.clone()
    arr = best_x.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
    return Image.fromarray(arr)


def run_pgd_dinov2_whitebox(ms: ModelSuite, img_pil, target_h_u8, eps_255: int, steps: int = 16):
    """Tripwire-WM Appendix E white-box hinge-loss PGD on DINOv2-giant + SemBind_128 hash head."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    eps = eps_255 / 255.0
    step_sz = eps / 8.0
    x0 = torch.from_numpy(np.asarray(img_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()
    x_adv = x0.clone().detach()
    y_pm = torch.from_numpy((2.0 * target_h_u8.astype(np.float32) - 1.0)).cuda().unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    ms.dino_model.cuda(); ms.sb_hasher.cuda()
    best_dist = 999
    best_x = x0.clone()
    try:
        for _ in range(steps):
            x_adv.requires_grad_(True)
            x_256 = F.interpolate(x_adv, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            x_224 = x_256[:, :, 16:240, 16:240]
            x_norm = (x_224 - mean) / std
            cls = ms.dino_model(pixel_values=x_norm).last_hidden_state[:, 0, :]
            cls = F.normalize(cls, dim=1)
            logits = ms.sb_hasher.hash_head(ms.sb_hasher.proj_head(ms.sb_hasher.encoder(cls)))[:, :128]
            loss = F.relu(1.0 - y_pm * logits).mean()
            grad = torch.autograd.grad(loss, x_adv)[0]
            if not torch.isfinite(grad).all().item():
                raise C2SampleError("Nonfinite DINOv2 PGD input gradient")
            with torch.no_grad():
                x_adv = x_adv - step_sz * grad.sign()
                x_adv = torch.clamp(x_adv, x0 - eps, x0 + eps).clamp(0.0, 1.0).detach()
                xq = torch.round(x_adv * 255.0) / 255.0
                x_224q = F.interpolate(xq, size=(256, 256), mode="bicubic", align_corners=False).clamp(0.0, 1.0)[:, :, 16:240, 16:240]
                clsq = F.normalize(ms.dino_model(pixel_values=(x_224q - mean) / std).last_hidden_state[:, 0, :], dim=1)
                lq = ms.sb_hasher.hash_head(ms.sb_hasher.proj_head(ms.sb_hasher.encoder(clsq)))[:, :128]
                bq = (lq > 0.0).to(torch.uint8).squeeze(0).cpu().numpy()
                dist = int(np.sum(bq != target_h_u8))
                if dist < best_dist:
                    best_dist = dist
                    best_x = xq.clone()
    finally:
        ms.dino_model.cpu(); ms.sb_hasher.cpu(); torch.cuda.empty_cache()
    arr = best_x.squeeze(0).permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
    return Image.fromarray(arr)


def pc_row(identity: dict, drift: dict, tau_ham: float, tau_cos: float, verify) -> dict:
    row = {
        **identity,
        "drift": drift,
        "pc_ham_flag": drift["ham_bits"] > tau_ham,
        "pc_cos_flag": None if "cos_drift" not in drift else drift["cos_drift"] > tau_cos,
        "pre_pc_v94": None, "post_pc_v94": None, "error": None,
        "sign_detected": None, "ecc_decoded": None, "index_hat": None,
        "index_recovered": None, "gs_raw_match": None, "veto_triggered": None,
    }
    row["pc_flag"] = row["pc_ham_flag"] or row["pc_cos_flag"] is True
    try:
        result = verify()
        if result.get("invalid_input"):
            raise C2SampleError("Base verifier rejected invalid inversion input")
        verdict = verifier_t94(result)
    except C2SampleError as err:
        row["error"] = {"stage": "base_verifier", "message": str(err)}
    else:
        row.update(
            pre_pc_v94=verdict, post_pc_v94=post_pc_verdict(verdict, row["pc_flag"]),
            sign_detected=result["sign_detected"], ecc_decoded=result["ecc_decoded"],
            index_hat=result["index_hat"], index_recovered=result["index_hat"] == identity["pos"],
            gs_raw_match=result["gs_raw_match"], veto_triggered=result["veto_triggered"],
        )
    return row


def load_or_calibrate_pc(ms, manifest, purifier_meta, calibration_path, provenance, write_json, q64, q128):
    import numpy as np

    if calibration_path.exists():
        calibration = read_json(calibration_path)
    else:
        print("=== [Stage C2] Calibrating PC on disjoint aux_pc_100 ===", flush=True)
        prompts = [row["prompt"] for row in manifest["aux_pc_100"]]
        require(len(prompts) == 100 and all(isinstance(p, str) and p for p in prompts),
                "Expected 100 frozen PC calibration prompts")
        rng = np.random.default_rng(2026120399)
        latents = rng.standard_normal((len(prompts), 4, 64, 64)).astype(np.float32)
        raw = ms.generate_native(prompts, latents, bs=10)
        purified = purify_batch_pc(ms, raw, base_seed=99000, bs=10)
        e_raw, e_pur = ms.encode_sscd(raw), ms.encode_sscd(purified)
        b_raw, b_pur = ms.encode_dinov2_128(raw), ms.encode_dinov2_128(purified)
        d_q64 = [pc_drift_sscd(a, b, q64) for a, b in zip(e_raw, e_pur)]
        d_q128 = [pc_drift_sscd(a, b, q128) for a, b in zip(e_raw, e_pur)]
        cos = np.asarray([r["cos_drift"] for r in d_q64])
        ham64 = np.asarray([r["ham_bits"] for r in d_q64])
        ham128 = np.asarray([r["ham_bits"] for r in d_q128])
        dino = np.asarray([pc_drift_dinov2(a, b)["ham_bits"] for a, b in zip(b_raw, b_pur)])
        require(all(len(x) == 100 and np.isfinite(x).all() for x in (cos, ham64, ham128, dino)),
                "Missing or nonfinite PC calibration drift")
        q99_cos, q99_q64, q99_q128, q99_dino = (float(np.quantile(x, 0.99)) for x in (cos, ham64, ham128, dino))
        calibration = {
            "n_disjoint_clean": len(prompts), "purifier_metadata": purifier_meta, "provenance": provenance,
            "calibration_note": "99th percentiles on unwatermarked disjoint aux_pc_100 clean images.",
            "sscd_cos_drift_q99": q99_cos, "sscd_cos_drift_max": float(cos.max()),
            "sscd_q64_ham_q99": q99_q64, "sscd_q64_ham_max": int(ham64.max()),
            "sscd_q128_ham_q99": q99_q128, "sscd_q128_ham_max": int(ham128.max()),
            "dinov2_128_ham_q99": q99_dino, "dinov2_128_ham_max": int(dino.max()),
            "aux_cal_realized_or_alarm_q64": int(np.count_nonzero((cos > q99_cos) | (ham64 > q99_q64))),
            "aux_cal_realized_or_alarm_q128": int(np.count_nonzero((cos > q99_cos) | (ham128 > q99_q128))),
            "aux_cal_realized_alarm_dino": int(np.count_nonzero(dino > q99_dino)),
        }
        write_json(calibration_path, calibration)

    require(
        calibration["n_disjoint_clean"] == 100 and calibration["provenance"] == provenance
        and calibration["purifier_metadata"] == purifier_meta
        and all(math.isfinite(calibration[k]) for k in (
            "sscd_cos_drift_q99", "sscd_q64_ham_q99", "sscd_q128_ham_q99", "dinov2_128_ham_q99",
        )),
        f"PC calibration provenance or schema mismatch in {calibration_path}",
    )
    return calibration


def run_stage_c2(arms: List[str], eps_list: List[int], target_mode: str = "released"):
    import numpy as np
    import gateC_core as core
    import stageC1_confirm100_runner as c1

    require(target_mode in ("released", "draft_oracle"), "Invalid target mode")
    require(arms and len(arms) == len(set(arms)) and set(arms) <= set(C2_ARMS), "Invalid C2 arms")
    require(eps_list and len(eps_list) == len(set(eps_list))
            and all(0 < eps <= 255 for eps in eps_list), "Invalid PGD budgets")
    out_c2 = c1.GATEC_ROOT / "stageC2_pgd_pc"
    cnf_dir = c1.OUT_C1 / "confirm100"
    cal_path = c1.OUT_C1 / "cal50_frozen_thresholds.json"
    cohort_path = cnf_dir / "expected_imprint_cohort.json"
    aux_path = c1.OUT_C1 / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
    manifest, proto, q64, q128 = c1.load_frozen_manifest_and_projs()
    cal = c1.validate_frozen_cal50(cal_path)
    cohort = read_json(cohort_path)
    p_j = np.asarray(read_json(aux_path)["p_j"], dtype=np.float64)
    require(p_j.shape == (128,) and np.isfinite(p_j).all() and np.all((p_j > 0) & (p_j < 0.5)),
            "Invalid Appendix D bit weights")
    key_names = [f"confirm_block_{bid}" for bid in range(5)]
    key_digests = {str(bid): file_sha256(c1.key_file_path(name)) for bid, name in enumerate(key_names)}
    frozen = {
        "cal_sha256": file_sha256(cal_path),
        "manifest_sha256": file_sha256(c1.MANIFEST_PATH),
        "protocol_sha256": file_sha256(c1.PROTO_PATH),
        "cohort_sha256": file_sha256(cohort_path),
        "aux_fit_sha256": file_sha256(aux_path),
    }
    inputs = {
        arm: preflight_cross_cohort(cnf_dir, arm, manifest, proto, cohort, {
            **frozen, "arm_config_sha256": config_sha256(c1.CORE_ARMS[arm]), "key_sha256": key_digests,
        })
        for arm in arms
    }
    thresholds = {arm: c1.extract_frozen_thresholds(cal, arm, "plain_ddim50") for arm in arms}
    for arm, (primary, _, _) in thresholds.items():
        require("t94" in primary and math.isfinite(primary["t94"]), f"Missing finite frozen t94 for {arm}")

    codes = {"c2": file_sha256(Path(__file__)), "c1": file_sha256(Path(c1.__file__)),
             "core": file_sha256(Path(core.__file__))}
    model_paths = (c1.SSCD_PATH, c1.SEMBIND_DIR / "dinov2-giant/model.safetensors",
                   c1.SEMBIND_DIR / "dinov2-giant/config.json",
                   c1.SEMBIND_DIR / "dinov2-giant/preprocessor_config.json",
                   c1.SEMBIND_DIR / "sembind_masker.pth", c1.SEMBIND_CODE_DIR / "model.py")
    hash_implementations = {
        "sscd": {path.name: file_sha256(path) for path in model_paths[:1]},
        "dinov2_128": {path.name: file_sha256(path) for path in model_paths[1:]},
    }
    keys = [c1.load_existing_key(name) for name in key_names]
    ms = c1.ModelSuite(load_dinov2=True, load_lpips=False)
    purifier_meta = inspect_purifier_metadata(ms)
    pc_cal_path = out_c2 / "pc_disjoint_cal100.json"
    pc_cal = load_or_calibrate_pc(
        ms, manifest, purifier_meta, pc_cal_path, {
            **frozen, "code_sha256": codes, "hash_implementations": hash_implementations,
        }, c1.atomic_write_json, q64, q128,
    )

    for arm in arms:
        spec = c1.CORE_ARMS[arm]
        channel = c1.make_channel_c1(arm)
        hmode = spec["hash_mode"]
        sscd = hmode == "sscd"
        q_proj = (q128 if spec["msg_bits"] == 128 else q64) if sscd else None
        th_p, th_s, _ = thresholds[arm]
        tau_cos = pc_cal["sscd_cos_drift_q99"]
        ham_key = f"sscd_q{spec['msg_bits']}_ham_q99" if sscd else "dinov2_128_ham_q99"
        tau_ham = pc_cal[ham_key]
        records = inputs[arm]
        identities = [{k: r[k] for k in ("block_id", "pos", "source_uid", "dataset")} for r in records]
        n = len(records)
        clean = [open_verified_rgb(r["release_path"], r["release_sha256"]) for r in records]
        base = [open_verified_rgb(r["imprint_path"], r["imprint_sha256"]) for r in records]
        require(all(im.size == (512, 512) for im in clean + base), f"Unexpected C2 RGB dimensions for {arm}")

        def encode(images):
            return ms.encode_sscd(images) if sscd else ms.encode_dinov2_128(images)

        def bits(features):
            return core.binarize_sscd(features, q_proj) if sscd else features

        def drift(raw, purified):
            dr = pc_drift_sscd(raw, purified, q_proj) if sscd else pc_drift_dinov2(raw, purified)
            if not all(math.isfinite(value) for value in dr.values()):
                raise C2SampleError("Nonfinite PC drift")
            return dr

        def verify(identity, latent, feature):
            return core.verify_sample_blind(
                latent, keys[identity["block_id"]], channel, is_dct_carrier=spec["is_dct"], hash_mode=hmode,
                query_emb=feature if sscd else None, query_bits=None if sscd else feature,
                Q_proj=q_proj, p_j=None if sscd else p_j, veto_before_ecc=spec["veto_before_ecc"],
                ref_z1_th=5.0, ref_torig_th=2.0, thresholds_primary=th_p, thresholds_sym=th_s,
            )

        if target_mode == "released":
            # Preserve the frozen released-target encoder's original per-block batch boundaries.
            per_block = n // 5
            targets = np.concatenate([bits(encode(clean[i:i + per_block])) for i in range(0, n, per_block)])
        else:
            draft_bits = {}
            for bid in range(5):
                path = cnf_dir / f"block_{bid}/arms/{arm}/rel_features.npz"
                with np.load(path) as oracle:
                    draft_bits[bid] = oracle["h_true"].astype(np.uint8)
            targets = np.asarray([draft_bits[r["block_id"]][r["pos"]] for r in records])
        require(targets.shape == (n, spec["msg_bits"]), f"Unexpected target shape for {arm}")
        base_bits = bits(encode(base))
        require(base_bits.shape == targets.shape, f"Unexpected source hash shape for {arm}")
        arm_config_sha = config_sha256(spec)
        pgd_config_sha = config_sha256({
            "code_sha256": codes, "hash_implementation": hash_implementations[hmode],
            "arm_config_sha256": arm_config_sha, "hash_mode": hmode, "target_mode": target_mode,
            "steps": 16, "step_size_fraction": 1 / 8, "rgb_size": [512, 512], "dtype": "float32",
        })
        arm_res = {
            "schema_version": 1, "status": "RUNNING", "arm": arm, "target_mode": target_mode,
            "isolation_boundary": (
                "The PGD target is computed from the release PNG. The process also holds keys for blind verification."
                if target_mode == "released"
                else "Oracle diagnostic uses the private Pass-1 commitment as its PGD target."
            ),
            **frozen, "key_sha256": key_digests, "arm_config_sha256": arm_config_sha,
            "pgd_config_sha256": pgd_config_sha, "pc_cal_sha256": file_sha256(pc_cal_path),
            "n_coco_confirm": n, "expected_n_coco": n,
            "coco_positions_by_block": {
                str(bid): [r["pos"] for r in records if r["block_id"] == bid] for bid in range(5)
            },
            "purifier_metadata": purifier_meta, "tau_pc_ham": tau_ham, "tau_pc_cos": tau_cos,
            "genuine_pc_audit": {}, "eps": {},
        }
        out_path = out_c2 / f"pgd_pc_{arm}_{target_mode}.json"
        c1.atomic_write_json(out_path, arm_res)
        for offset, cond in enumerate(PC_CONDITIONS):
            images = clean if cond == "clean" else [
                c1.apply_distortion(image, cond, seed=70000 + r["block_id"] * 100 + r["pos"])
                for image, r in zip(clean, records)
            ]
            purified = purify_batch_pc(ms, images, base_seed=91000 + offset * 1000, bs=10)
            raw_features, pur_features = encode(images), encode(purified)
            latents = ms.invert_plain_ddim(images, bs=10)
            require_same_length(n, raw_features, pur_features, latents)
            rows = [
                build_pc_row(identity, a, b, latent, verify, drift, tau_ham, tau_cos)
                for identity, a, b, latent in zip(identities, raw_features, pur_features, latents)
            ]
            arm_res["genuine_pc_audit"][cond] = cohort_accounting(rows)
            c1.atomic_write_json(out_path, arm_res)

        for eps in eps_list:
            print(f"=== [Stage C2 PGD+PC | target={target_mode}] {arm} | eps={eps}/255 (N={n} COCO) ===", flush=True)
            adv_dir = out_c2 / target_mode / arm / f"eps_{eps}"
            adv_dir.mkdir(parents=True, exist_ok=True)
            adversarial, details = [], []
            for r, identity, source, target in zip(records, identities, base, targets):
                path = adv_dir / f"b{r['block_id']}_k{r['pos']:02d}.png"
                prov = {
                    **identity, "eps_255": eps, "pgd_config_sha256": pgd_config_sha,
                    "release_sha256": r["release_sha256"], "imprint_sha256": r["imprint_sha256"],
                    "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
                }
                cached = load_cached_adversarial(path, prov)
                try:
                    if cached is None:
                        image = (run_pgd_sscd_whitebox(ms, source, target, q_proj, eps)
                                 if sscd else run_pgd_dinov2_whitebox(ms, source, target, eps))
                        image, linf, adv_sha = publish_adversarial(
                            path, image, source, eps, prov, c1.atomic_write_json,
                        )
                    else:
                        image, linf, adv_sha = cached, verify_rgb_budget(source, cached, eps), file_sha256(path)
                    details.append({"linf_255": linf, "adversarial_sha256": adv_sha, "error": None})
                    adversarial.append(image)
                except C2SampleError as err:
                    details.append({"linf_255": None, "adversarial_sha256": None,
                                    "error": {"stage": "pgd", "message": str(err)}})
                    # Preserve the batch shape and per-image seed indices for other samples.
                    adversarial.append(source)

            purified = purify_batch_pc(ms, adversarial, base_seed=92000 + eps * 100, bs=10)
            latents = ms.invert_plain_ddim(adversarial, bs=10)
            raw_features, pur_features = encode(adversarial), encode(purified)
            require_same_length(n, raw_features, pur_features, latents)
            adv_bits = bits(raw_features)
            require(adv_bits.shape == targets.shape, f"Unexpected adversarial hash shape for {arm}")
            rows = []
            for idx, identity in enumerate(identities):
                detail = details[idx]
                row = {
                    **identity, "release_sha256": records[idx]["release_sha256"],
                    "imprint_sha256": records[idx]["imprint_sha256"],
                    "linf_255": detail["linf_255"], "adversarial_sha256": detail["adversarial_sha256"],
                    "target_hamming_before": int(np.count_nonzero(base_bits[idx] != targets[idx])),
                    "target_hamming_after": (None if detail["error"] else
                                             int(np.count_nonzero(adv_bits[idx] != targets[idx]))),
                }
                if detail["error"]:
                    rows.append(invalid_pc_row(row, detail["error"]))
                else:
                    rows.append(build_pc_row(row, raw_features[idx], pur_features[idx], latents[idx],
                                             verify, drift, tau_ham, tau_cos))
            arm_res["eps"][str(eps)] = cohort_accounting(rows)
            c1.atomic_write_json(out_path, arm_res)

        summaries = [*arm_res["genuine_pc_audit"].values(), *arm_res["eps"].values()]
        arm_res["status"] = "COMPLETE_WITH_ERRORS" if any(s["n_invalid"] for s in summaries) else "COMPLETE"
        c1.atomic_write_json(out_path, arm_res)
        print(f"Saved {out_path} ({arm_res['status']})", flush=True)


def invalid_pc_row(identity: dict, error: dict) -> dict:
    return {
        **identity, "error": error, "pre_pc_v94": None, "post_pc_v94": None, "drift": None,
        "pc_flag": None, "pc_ham_flag": None, "pc_cos_flag": None, "sign_detected": None,
        "ecc_decoded": None, "index_hat": None, "index_recovered": None, "gs_raw_match": None,
        "veto_triggered": None,
    }


def build_pc_row(identity, raw, purified, latent, verify, drift, tau_ham, tau_cos):
    try:
        measured = drift(raw, purified)
    except C2SampleError as err:
        return invalid_pc_row(identity, {"stage": "pc_drift", "message": str(err)})
    return pc_row(identity, measured, tau_ham, tau_cos, lambda: verify(identity, latent, raw))


if __name__ == "__main__":
    from gateC_core import bind_authorized_gpu, get_host_paths

    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-slot", type=int, required=True, choices=[0, 1, 2, 3, 5, 7])
    ap.add_argument("--arms", type=str, default=",".join((C2_ARMS[1], C2_ARMS[2], C2_ARMS[0])))
    ap.add_argument("--eps", type=str, default=",".join(map(str, C2_BUDGETS)))
    ap.add_argument("--target-mode", type=str, default="released", choices=["released", "draft_oracle"])
    args = ap.parse_args()
    dev_str = bind_authorized_gpu(args.gpu_slot)
    print(f"[HOST={get_host_paths()['host']} GPU {args.gpu_slot} BOUND] {dev_str}", flush=True)
    run_stage_c2(
        [a.strip() for a in args.arms.split(",") if a.strip()],
        [int(x) for x in args.eps.split(",") if x.strip()],
        target_mode=args.target_mode,
    )
