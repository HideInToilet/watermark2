import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.special import ndtri
import torch

from pilot import AUTH_BITS, AUTH_THRESHOLD, ROOT, RUN, ObjectFeatures, Payloads, get_key, seeded_rng, write_json

PROMPTS = [
    "A red bicycle on a sidewalk next to a parked blue car, both fully visible, realistic photography",
    "A yellow school bus parked next to a red fire hydrant, both fully visible, realistic photography",
    "A brown dog sitting on the grass beside a black backpack, both fully visible, realistic photography",
]
METHODS = ("graph64", "global64")
PREVIEW_STEPS = 12
FINAL_STEPS = 50


def idle_gpu():
    args = ["nvidia-smi", "--format=csv,noheader,nounits"]
    states = subprocess.check_output([*args, "--query-gpu=index,uuid,memory.used,utilization.gpu"], text=True)
    apps = subprocess.check_output([*args, "--query-compute-apps=gpu_uuid"], text=True)
    active = set(apps.splitlines())
    for line in states.splitlines():
        index, uuid, used, load = [value.strip() for value in line.split(",")]
        if int(index) != 6 and uuid not in active and int(used) <= 32 and int(load) == 0:
            return index, uuid
    return None


def encode_noise(message, pad, uniforms):
    tiled = np.tile(message.reshape(4, 8, 8), (1, 8, 8))
    encrypted = tiled ^ pad
    quantiles = np.clip((uniforms + encrypted) / 2, 1e-12, 1 - 1e-12)
    return ndtri(quantiles).astype(np.float32)[None]


def decode_noise(latent, pad):
    signs = (latent.reshape(4, 64, 64) > 0).astype(np.uint8)
    decrypted = signs ^ pad
    votes = decrypted.reshape(4, 8, 8, 8, 8).sum(axis=(1, 3))
    return (votes > 32).astype(np.uint8).ravel()


def transport(args):
    gpu = idle_gpu() if args.device != "cpu" else None
    if gpu is None and args.device == "gpu":
        raise SystemExit("No eligible idle GPU")
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu[1]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = "cuda:0" if gpu is not None else "cpu"
    dtype = torch.float16 if gpu is not None else torch.float32
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    os.environ.update(HF_HOME=str(ROOT / "cache/huggingface"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path[:0] = [str(ROOT / "envs/phase1_extra"), str(ROOT / "third_party/frozen/PGID_dc4ad96")]
    from pipe import pipe_utils

    indices = range(args.start, args.start + args.count)
    if args.start < 0 or args.count < 1 or indices.stop > len(PROMPTS):
        raise SystemExit("Case range outside the frozen prompts")
    run = RUN / args.output
    run.mkdir(exist_ok=True)
    write_json(run / "protocol.json", {
        "prompts": {i: PROMPTS[i] for i in indices}, "preview_steps": PREVIEW_STEPS,
        "output_steps": args.steps, "inverse_steps": args.steps, "steering": False,
        "device": device, "gpu_index": gpu[0] if gpu is not None else None,
        "method_bits": {m: 64 for m in args.methods}, "auth_bits": AUTH_BITS,
        "auth_threshold": AUTH_THRESHOLD, "native_gs_threshold": 181 / 256,
        "confirmation_role": "mechanism smoke test on independently specified prompts",
    })
    key = get_key()
    payloads = Payloads(key)
    pad = seeded_rng(key, "pilot:carrier:sign-pad").integers(0, 2, size=(4, 64, 64), dtype=np.uint8)
    auth = seeded_rng(key, "pilot:carrier:auth").integers(0, 2, size=AUTH_BITS, dtype=np.uint8)
    extractor = ObjectFeatures(device)
    provider = pipe_utils.create_diffusion_pipe(
        pretrained_model_name_or_path="Manojb/stable-diffusion-2-1-base",
        resolution=512, device=device, scheduler_name="DDIM", scheduler_inverse_name="DDIM",
        dtype=dtype, eager_loading=True, disable_tqdm=True,
    )
    pipe = provider.pipe
    pipe.set_progress_bar_config(disable=True)
    if device == "cpu" and args.steps < FINAL_STEPS:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    print(f"Loaded SD2.1 and detector on {device} {gpu}", flush=True)

    def render(prompt, noise, steps):
        with torch.inference_mode():
            return pipe(prompt, latents=torch.from_numpy(noise).to(device=device, dtype=dtype),
                        num_inference_steps=steps, height=512, width=512).images[0]

    rows = []
    for i in indices:
        prompt = PROMPTS[i]
        started = time.perf_counter()
        if args.preview_dir:
            with Image.open(args.preview_dir / f"{i:02d}_preview.png") as image:
                preview = image.convert("RGB")
        else:
            preview_noise = np.random.default_rng(2026113000 + i).standard_normal((1, 4, 64, 64)).astype(np.float32)
            preview = render(prompt, preview_noise, PREVIEW_STEPS)
        original, objects = extractor.describe(preview)
        preview.save(run / f"{i:02d}_preview.png")
        print(f"Case {i}: preview in {time.perf_counter() - started:.1f}s; objects={[o['label'] for o in objects]}", flush=True)
        row = {"case": i, "prompt": prompt, "preview_objects": objects, "methods": {}}
        rows.append(row)
        uniforms = np.random.default_rng(2026113100 + i).random((4, 64, 64))
        for method in args.methods:
            payload = payloads.encode(original, method)
            if payload is None:
                row["methods"][method] = {"status": "insufficient_preview_objects"}
                continue
            message = np.concatenate((auth, payload))
            noise = encode_noise(message, pad, uniforms)
            assert np.array_equal(decode_noise(noise, pad), message)
            started = time.perf_counter()
            generated = render(prompt, noise, args.steps)
            generated.save(run / f"{i:02d}_{method}.png")
            print(f"Case {i} {method}: rendered in {time.perf_counter() - started:.1f}s", flush=True)
            desc, final_objects = extractor.describe(generated)
            row["methods"][method] = {
                "status": "rendered", "objects": final_objects,
                "latent_codec_ber": 0.0,
                "direct_consistency": payloads.score(desc, payload, method),
                "whole_image_preview_cosine": float(np.dot(original["global"], desc["global"])),
            }
            write_json(run / "records.json", rows)
            started = time.perf_counter()
            with torch.inference_mode():
                inverted = provider.invert_images([generated], num_inference_steps=args.steps)["zT_torch"]
            recovered = decode_noise(inverted.detach().float().cpu().numpy(), pad)
            auth_ba = float(np.mean(recovered[:AUTH_BITS] == auth))
            row["methods"][method].update(
                status="complete", auth_ba=auth_ba, auth_ok=auth_ba > AUTH_THRESHOLD,
                native_full_ba=float(np.mean(recovered == message)),
                payload_ber=float(np.mean(recovered[AUTH_BITS:] != payload)),
                blind=payloads.score(desc, recovered[AUTH_BITS:], method),
            )
            write_json(run / "records.json", rows)
            print(f"Case {i} {method}: inverted in {time.perf_counter() - started:.1f}s", flush=True)
    write_json(run / "records.json", rows)
    write_json(run / "complete.json", {"n_cases": len(rows), "device": device})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", default="transport")
    parser.add_argument("--steps", type=int, choices=[8, FINAL_STEPS], default=FINAL_STEPS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--preview-dir", type=Path)
    transport(parser.parse_args())
