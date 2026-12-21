"""Execute the two-pass ClaimBind study on one authorized remote GPU."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from experiments import relation_protocol as p


def pixel(im):
    if im.mode != "RGB" or im.size != (512, 512):
        raise ValueError("Expected 512x512 RGB")
    return hashlib.sha256(im.tobytes()).hexdigest()


def path(kind, group):
    return p.CACHE / f"{kind}-{group[0]:03d}.npz"


def dump(dest, stamp, group, **arrays):
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, stamp=stamp, positions=group, **arrays)
    tmp.replace(dest)


def fetch(dest, stamp, group):
    with np.load(dest, allow_pickle=False) as f:
        if str(f["stamp"]) != stamp or f["positions"].tolist() != group:
            raise ValueError("Different study")
        return {k:f[k] for k in f if k not in ("stamp", "positions")}


def network():
    return p.verifier.GroundedClaimEngine(
        *(os.environ[k] for k in ("GDINO", "CLIP", "BLIP", "PILOTBIND_SSCD")), device="cuda")


def pipeline():
    return p.sd.SD21Wrapper(os.environ["PILOTBIND_SD21"], device="cuda")


def vector(e, im):
    return p.v5.combine_global_unit(*e.extract_global_features(im), w_sscd=.90)


def generate(model, ids, zs):
    ims = model.generate_batch([p.prompt(i) for i in ids], zs, steps=50, guidance=7.5)
    if len(ids) != len(ims) or len(set(map(pixel, ims))) != len(ids):
        raise ValueError("Generation failure")
    return ims


def run_drafts(stamp):
    model = pipeline()
    for group in p.groups():
        dest = path("draft", group)
        if not dest.exists():
            imgs = generate(model, group, [p.draft(i)["z_draft"] for i in group])
            dump(dest, stamp, group, rgb=np.stack([np.asarray(x) for x in imgs]))
        fetch(dest, stamp, group)
        progress("draft", group)


def run_anchors(stamp):
    e = network()
    for group in p.groups():
        dest = path("anchor", group)
        if not dest.exists():
            rgb = fetch(path("draft", group), stamp, group)["rgb"]
            vecs = [vector(e, Image.fromarray(a)) for a in rgb]
            dump(dest, stamp, group, global_vec=np.stack(vecs))
        v = fetch(dest, stamp, group)["global_vec"]
        if v.shape != (len(group),1280) or not np.isfinite(v).all():
            raise ValueError("Invalid feature bank")
        progress("anchor", group)


def run_releases(stamp):
    model = pipeline()
    for group in p.groups():
        dest = path("release", group)
        if not dest.exists():
            anchors = fetch(path("anchor", group), stamp, group)["global_vec"]
            z = []
            for i, g in zip(group, anchors, strict=True):
                carrier = p.issuer(p.keygroup(i))
                z.append(carrier.embed_hybrid(p.draft(i), g, p.code.pack(p.intent(i)))["z_wm"])
            imgs = generate(model, group, z)
            dump(dest, stamp, group, rgb=np.stack([np.asarray(x) for x in imgs]))
        fetch(dest, stamp, group)
        progress("release", group)


def photo(i):
    with Image.open(p.photos()[i]) as im:
        return im.convert("RGB").resize((512,512), Image.Resampling.BICUBIC)


def queries(model, group, clean, clean_inv, task):
    if task == "Natural":
        return [photo(i) for i in group]
    if task == "Unsigned":
        return generate(model, group, [p.unmarked(i) for i in group])
    if task == "RepromptSD21":
        # Existing same-model basic Reprompt, using only a blind clean inversion.
        return generate(model, [p.target(i) for i in group], list(clean_inv))
    if task == "JPEG90" or task == "JPEG25":
        return [p.sd.apply_jpeg(x, int(task[-2:])) for x in clean]
    if task == "Blur3":
        return [p.sd.apply_blur3(x) for x in clean]
    if task == "Resize0.75":
        return [p.sd.apply_resize75(x) for x in clean]
    raise ValueError("Unknown query")


def run_inversions(stamp):
    model = pipeline()
    for group in p.groups():
        data = fetch(path("release", group), stamp, group)
        clean = [Image.fromarray(x) for x in data["rgb"]]
        clean_inv = None
        for task in p.TASKS:
            dest = path(task, group)
            if not dest.exists():
                imgs = clean if task == "Clean" else queries(model, group, clean, clean_inv, task)
                z = np.stack(model.invert_batch(imgs, steps=50)).astype(np.float32)
                dump(dest, stamp, group, rgb=np.stack([np.asarray(x) for x in imgs]), latent=z)
            data = fetch(dest, stamp, group)
            if data["latent"].shape != (len(group),4,64,64) or not np.isfinite(data["latent"]).all():
                raise ValueError("Invalid blind inversion")
            if task == "Clean":
                clean_inv = data["latent"]
        progress("invert", group)


def observed(engine, x, z, group):
    im = Image.fromarray(x)
    result = p.verify.blind(engine, im, p.issuer(group), z, vector(engine, im), p.RHO)
    return dict(read=result, rgb=pixel(im), inversion=hashlib.sha256(z.tobytes()).hexdigest())


def record(group):
    return p.CACHE / f"read-{group[0]:03d}.json"


def run_verification(stamp):
    e = network()
    for group in p.groups():
        dest = record(group)
        if not dest.exists():
            rows = []
            for task in p.TASKS:
                data = fetch(path(task, group), stamp, group)
                for i, x, z in zip(group, data["rgb"], data["latent"], strict=True):
                    which = p.keygroup(i)
                    rows.append(dict(i=i, task=task, **observed(e, x, z, which)))
                    if task == "Clean":
                        wrong = (which+1) % (p.keygroup(p.N-1)+1)
                        rows.append(dict(i=i, task="WrongKey", **observed(e, x, z, wrong)))
            p.save(dest, dict(stamp=stamp, records=rows))
        check = json.loads(dest.read_bytes())
        if check["stamp"] != stamp or len(check["records"]) != len(group)*(len(p.TASKS)+1):
            raise ValueError("Missing readouts")
        progress("verify", group)


def progress(stage, group):
    n = group[-1]+1
    if n in (p.N, p.BATCH) or n % 32 == 0:
        print(stage, n, p.N, round(time.monotonic()-START, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux" or os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Use the designated remote host")
    stamp = p.lock(__file__, create=args.seal)
    print("protocol", stamp, flush=True)
    if args.seal:
        return
    import torch
    if not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-") or torch.cuda.device_count() != 1:
        raise RuntimeError("One visible device selected by UUID is required")
    for stage in (run_drafts, run_anchors, run_releases, run_inversions, run_verification):
        stage(stamp)
        gc.collect()
        torch.cuda.empty_cache()
    print("finished", p.N, flush=True)


START = time.monotonic()
if __name__ == "__main__":
    main()
