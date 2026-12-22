"""Match each original GenEval prompt to its own draft, release and independent unsigned draw."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from experiments import relation_protocol as p
from experiments import run_relation_panel as run
from PIL import Image

import run_region_panel as region

PHASES = ("draft", "release", "Unsigned")
STUDIES = ("original", "region")


def plan(create=False):
    if os.getenv("PILOTBIND_REMOTE") != "1" or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use the remote CPU")
    model = Path(os.environ["PILOTBIND_CLIP"])
    files = {
        q.name: p.sha(q)
        for q in sorted(model.iterdir())
        if q.suffix in (".json", ".safetensors", ".txt")
    }
    if not {"model.safetensors", "config.json", "preprocessor_config.json"} <= files.keys():
        raise ValueError("Local CLIP-L/14 assets missing")
    meta = dict(
        intent=p.lock(run.__file__),
        region=region.lock(),
        files=files,
        source=p.sha(__file__),
        prompts="Original GenEval text, no region-specific prompts. No negative text.",
        model="OpenAI CLIP ViT-L/14, CPU float32, default processor, no logit scale",
        quality="Pairwise unit image vs original text cosine and draft vs release image cosine. Descriptive global metrics only.",
        secondary="RGB PSNR for draft vs release within the same renderer.",
        renderers=list(STUDIES),
        phases=list(PHASES),
    )
    file = region.PUBLIC / "similarity_protocol.json"
    if create and not file.exists():
        p.save(file, meta)
    if json.loads(file.read_bytes()) != meta:
        raise ValueError("Changed alignment study")
    return meta, p.fingerprint(meta), model


def batches(stage, meta):
    old = stage == "original"
    chosen = [i for arm in region.ARMS for i in region.ids(arm)]
    sets = p.groups() if old else [g for arm in region.ARMS for g in region.groups(arm)]
    block = run.path if old else region.cache
    stamp = meta["intent"] if old else meta["region"]
    for g in sets:
        ids = [i for i in g if i in chosen]
        if ids:
            entries = {}
            for k in PHASES:
                q = run.fetch(block(k, g), stamp, g)["rgb"]
                if q.shape != (len(g), 512, 512, 3) or q.dtype != np.uint8:
                    raise ValueError("Unexpected RGB batch")
                entries[k] = q[[g.index(i) for i in ids]]
            yield ids, entries


def compute(stage):
    meta, stamp, model = plan()
    import torch
    from transformers import CLIPModel, CLIPProcessor

    fn = torch.nn.functional.normalize
    net = CLIPModel.from_pretrained(
        model, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
    ).eval()
    if net.config.vision_config.patch_size != 14 or net.config.vision_config.image_size != 224:
        raise ValueError("Expect CLIP-L/14 at 224 pixels")
    proc = CLIPProcessor.from_pretrained(model, local_files_only=True)
    records = []
    start = time.monotonic()
    with torch.inference_mode():
        for ids, rgb in batches(stage, meta):
            prompts = [p.prompt(i) for i in ids]
            tokens = proc(text=prompts, padding=True, truncation=False, return_tensors="pt")
            if tokens.input_ids.shape[1] > net.config.text_config.max_position_embeddings:
                raise ValueError("Long text")
            v = fn(net.get_text_features(**tokens), dim=1)
            imgs = {}
            for k in PHASES:
                inputs = proc(images=[Image.fromarray(x) for x in rgb[k]], return_tensors="pt")
                imgs[k] = fn(net.get_image_features(**inputs), dim=1)
            for j, i in enumerate(ids):
                mse = float(np.mean((rgb["release"][j].astype(float) - rgb["draft"][j]) ** 2))
                if mse == 0:
                    raise ValueError("Release identical to draft")
                records.append(
                    dict(
                        i=i,
                        tag=p.cases()[i]["tag"],
                        text=hashlib.sha256(prompts[j].encode()).hexdigest(),
                        image={k: hashlib.sha256(rgb[k][j].tobytes()).hexdigest() for k in PHASES},
                        cosine={k: float(v[j] @ imgs[k][j]) for k in PHASES},
                        similarity=float(imgs["draft"][j] @ imgs["release"][j]),
                        psnr=float(10 * np.log10(255**2 / mse)),
                    )
                )
            if len(records) // 40 != (len(records) - len(ids)) // 40 or len(records) == len(ids):
                print(stage, len(records), round(time.monotonic() - start, 1), flush=True)
    if [r["i"] for r in records] != [i for arm in region.ARMS for i in region.ids(arm)]:
        raise ValueError("Missing or reordered subjects")
    out = region.PUBLIC / f"similarity_{stage}.json"
    p.save(out, dict(stamp=stamp, study=stage, records=records))
    print("complete", stage, p.sha(out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=("seal", *STUDIES))
    args = cli.parse_args()
    if args.study == "seal":
        print("held", plan(True)[1])
    else:
        compute(args.study)
