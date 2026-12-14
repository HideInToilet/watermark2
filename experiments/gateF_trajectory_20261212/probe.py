"""Blind path diagnostics on existing RGB files. No feature uses source truth."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

BASE = Path("/data/liyanlei/watermark2_exp")
D = BASE / "gateD"
C = BASE / "gateC/stageC1_confirm100"
ARM = "dct_tail_r24_2048_128"
TIMES = (0, 5, 15, 30, 45, 50)
BANDS = (0, 8, 16, 24, 40, 56, 72, 91)
SLOTS = {2: "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de",
         3: "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745"}
C_KEYS = (
    "375b56102d9fd4541e5698905f88fc9ae716c54b9e29a029e24b81130f58bb9f",
    "00683b792e7e9d08eb94c672ba675a7b2116babb6118c7569217209a391c9b25",
    "d823229a601f673a5a7aa46e7714d275eb15eac0cfe145592bdb3787fc1c6fd2",
    "bb6cd9293bbd4a5db8178d4c304199198480b75be3bf936f743d6759ce42a96c",
    "9869cfa54ed11a841e51df5f8bb306d6126ee8d29a09d08e8004ffceb01474a4",
)
EDITS = ("jpeg70", "blur3", "noise001", "median7", "resize05",
         "jpeg25", "noise005", "bright2", "erasing25")
IMPRINT = ("sibling_imprint_s150", "cross_imprint_s150")
CONDITIONS = ("clean", *IMPRINT, *EDITS, "regen_s06", "vae_rt", "reprompt_sd21",
              "reprompt_sd15", "scrub_mag", "scrub_q25", "reflect05",
              "sibling_imprint_s151", "cross_imprint_s151", "pgd_2", "pgd_4", "pgd_8", "pgd_12")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pin(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")
    return path


def bind(slot):
    if not BASE.is_dir() or sys.platform != "linux":
        raise RuntimeError("196 only")
    uuid = SLOTS[slot]
    def smi(query):
        return subprocess.check_output(["nvidia-smi", "-i", uuid, query,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    index, used, util = map(int, smi("--query-gpu=index,memory.used,utilization.gpu").split(","))
    if index != slot or used > 50 or util != 0 or smi("--query-compute-apps=pid"):
        raise RuntimeError(f"GPU {slot} not idle")
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HOME="/data/liyanlei/huggingface")
    compat = D / "gatec_compat"
    pin(compat / "gateC_core.py", "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a")
    pin(compat / "stageC1_confirm100_runner.py",
        "b820da255d4ebccd0e25f1276948f4b8b88a8d0b75015fce1d5239485d87d5f2")
    sys.path.insert(0, str(compat))
    import gateC_core as core
    import stageC1_confirm100_runner as c1
    print(core.bind_authorized_gpu(slot, host="196"), flush=True)
    return core, c1


def trajectory(ms, images):
    """Tap the existing 50-step inverse scheduler without changing its updates."""
    steps = {}
    scheduler = ms.inv_sched
    original = scheduler.step
    count = 0

    def observe(output, t, sample, **kwargs):
        nonlocal count
        if count in TIMES:
            steps[count] = sample.detach().clone()
        count += 1
        return original(output, t, sample, **kwargs)

    scheduler.step = observe
    try:
        final = ms.invert_plain_ddim(images, bs=len(images))
    finally:
        scheduler.step = original
    if count != 50:
        raise ValueError("Unexpected inversion length")
    return np.stack([steps[k].float().cpu().numpy() for k in TIMES[:-1]] + [final], axis=1)


def profile(path, reference):
    """Per-band reference alignment, endpoint alignment, and partial correlation."""
    radius = np.tile(np.hypot(*np.indices((64, 64))).ravel(), 4)
    result = []
    for lo, hi in zip(BANDS, BANDS[1:]):
        use = (radius >= lo) & (radius < hi)
        w, z = reference[use], path[:, use]
        w = w / max(np.linalg.norm(w), 1e-12)
        norms = np.linalg.norm(z, axis=1)
        u = z / np.maximum(norms[:, None], 1e-12)
        a, b = u @ w, u @ u[-1]
        partial = (a[:-1] - b[:-1] * a[-1]) / np.sqrt(
            np.maximum(1e-12, (1 - b[:-1] ** 2) * (1 - a[-1] ** 2)))
        result.append(np.concatenate([a, b[:-1], partial, norms / np.sqrt(use.sum())]))
    return np.array(result).round(8).tolist()


def features(core, channel, key, q, states, embedding):
    verdict = core.verify_sample_blind(states[-1], key, channel, is_dct_carrier=True,
        hash_mode="sscd", query_emb=embedding, Q_proj=q, veto_before_ecc=True)
    if verdict["invalid_input"] or not np.isfinite(states).all():
        raise ValueError("Invalid inversion")
    row = {k: bool(verdict[k]) for k in ("sign_detected", "ecc_decoded", "veto_triggered")}
    row["eligible"] = row["sign_detected"] and bool(verdict["eligible_for_accept"])
    if not row["eligible"]:
        return row
    signs = verdict["sigma_hat"]
    regenerated = channel.embed(verdict["index_hat"], key.k_prng, signs, signs, verdict["h_dec"])
    reference = core.latent_to_dct(regenerated["z_wm"])
    freq = np.stack([core.latent_to_dct(z) for z in states])
    row.update(semantic=float(verdict["score_primary_raw"]), z1=float(verdict["Z1_all"]),
               profile=profile(freq, reference))
    return row


def inputs(c1, arm_dir, cohort, condition, positions):
    entries = []
    if cohort != "cal":
        meta = read(arm_dir / "prep_meta.json")["rows"]
    for i in positions:
        expected = None
        if cohort == "cal":
            path = arm_dir / f"images/{i:03d}.png"
        elif condition == "clean" or (cohort == "C" and condition in EDITS):
            path = arm_dir / f"images/{i:02d}.png"
            expected = meta[i]["png_sha256"]
        elif "imprint" in condition:
            group, step = condition.rsplit("_", 1)
            folder = arm_dir / "imprint_live" / group
            path = folder / f"{i:02d}_{step}.png"
            fidelity = read(folder / "imprint_fidelity.json")["rows"]
            rec, = [x for x in fidelity if x["pos"] == i]
            if rec["source_uid"] != meta[i]["source_uid"]:
                raise ValueError("Wrong Imprint source")
            expected = rec[f"sha256_{step}"]
        elif condition.startswith("pgd_"):
            path = arm_dir / ("pgd_eps_" + condition[4:]) / f"{i:02d}.png"
            expected = read(path.with_suffix(".json"))["png_sha256"]
        else:
            path = arm_dir / "eval_core/condition_inputs" / condition / f"{i:02d}.png"
        if expected:
            pin(path, expected)
        with Image.open(path) as src:
            im = src.convert("RGB")
        if cohort != "D" and condition in EDITS:
            im = c1.apply_distortion(im, condition, seed=20261212 + i)
        entries.append((i, im, sha256(im.tobytes()).hexdigest()))
    return entries


def tasks(slot):
    if slot == 2:
        for cond in ("clean", *EDITS):
            yield "cal", 0, cond, list(range(50))
    else:
        for cond in ("clean", *IMPRINT, *EDITS):
            for block in range(5):
                yield "C", block, cond, [0, 1, 2, 3, 10, 11, 12, 13]
    for cond in CONDITIONS:
        for block in range(slot - 2, 8, 2):
            yield "D", block, cond, list(range(16))


def location(cohort, block):
    if cohort == "cal":
        return C / "cal50/arms" / ARM, pin(C / "keys/cal50_key.pkl",
            "81ef1c8258be0db96cb7e326a1cbd2463192a33f7bd081ea33c68024967648bf")
    if cohort == "C":
        return C / f"confirm100/block_{block}/arms" / ARM, pin(
            C / f"keys/confirm_block_{block}.pkl", C_KEYS[block])
    pins = read(pin(D / "confirm_key_digests.json",
        "f8853809f1b8a63e607b7adfa68e9f9c6ec72ac84ccc043497bdd760f5706f35"))
    return (D / f"confirm128/gpu{block % 4}" / ARM / f"confirm100/block_{block}/arms" / ARM,
            pin(D / f"private_keys/confirm128_{block}.pkl", pins[str(block)]))


def main(slot):
    os.umask(0o077)
    core, c1 = bind(slot)
    root = BASE / "gateF_trajectory_20261212" / digest(Path(__file__))[:16]
    root.mkdir(parents=True, exist_ok=True)
    _, _, _, q = c1.load_frozen_manifest_and_projs()
    channel = c1.make_channel_c1(ARM)
    ms = c1.ModelSuite(load_dinov2=False, load_lpips=False)
    for cohort, block, condition, positions in tasks(slot):
        dest = root / f"{cohort}_{block}_{condition}.json"
        stamp = time.monotonic()
        folder, key_path = location(cohort, block)
        key = core.BlindGSPP.load(key_path, use_fast_gf2=True)
        rows = []
        entries = inputs(c1, folder, cohort, condition, positions)
        for start in range(0, len(entries), 8):
            batch = entries[start:start + 8]
            images = [x[1] for x in batch]
            embeddings = ms.encode_sscd(images)
            traces = trajectory(ms, images)
            for (i, _, rgb), emb, states in zip(batch, embeddings, traces, strict=True):
                feat = features(core, channel, key, q, states, emb)
                rows.append(dict(pos=i, rgb=rgb, **feat))
        doc = dict(cohort=cohort, block=block, condition=condition, key_sha=digest(key_path),
                   slot=slot, code_sha=digest(Path(__file__)), rows=rows)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(doc, f, allow_nan=False)
        os.link(tmp, dest)
        tmp.unlink()
        print(dest.name, len(rows), sum(x["eligible"] for x in rows),
              round(time.monotonic() - stamp, 2), flush=True)
    print("COMPLETE", slot, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, choices=sorted(SLOTS), required=True)
    main(parser.parse_args().slot)
