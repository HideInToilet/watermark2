"""Generator adapter for the public MultiDiffusion region-based pipeline."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

UPSTREAM = "https://github.com/omerbt/MultiDiffusion"
REVISION = "69bcdcef437dfdbf48c53624d6bf6f397b5f4894"
SOURCE_SHA = "4d1a5bcd9025501b544c2881133caefaf8ff53d01714cc979a526f44daf6b50f"
BACKGROUND = "a photograph in a studio with a plain neutral background"
BOOTSTEPS = 20


def layout(meta):
    """Map the two *input* objects into fixed disjoint regions, without detector feedback."""
    tag, inc = meta["tag"], meta["include"]
    if tag not in ("color_attr", "position") or len(inc) != 2:
        raise ValueError("Expected a pair of colored or spatially related objects")
    if any(c["count"]!=1 for c in inc) or inc[0]["class"] == inc[1]["class"]:
        raise ValueError("Expected two distinct named objects")
    if tag=="position":
        rel, other = inc[1]["position"]
        if other!=0 or rel not in ("left of", "right of", "above", "below"):
            raise ValueError("Invalid reference")
    else:
        if any("color" not in c for c in inc):
            raise ValueError("Expected the two requested colors")
        rel = "right of"
    masks = np.zeros((3,1,64,64),dtype=np.float32)
    low, high = (2,1) if rel in ("left of", "above") else (1,2)
    masks[low,0,11:53,2:31] = 1.
    masks[high,0,11:53,33:62] = 1.
    if rel in ("above", "below"):
        masks=masks.swapaxes(2,3).copy()
    masks[0] = 1.-masks[1:].sum(0)
    if not (np.all(masks>=0) and np.all(masks.sum(0)==1)):
        raise ValueError("Invalid region tiling")
    prompts = [BACKGROUND]
    for c in inc:
        noun = " ".join(w for w in (c.get("color"), c["class"]) if w)
        prompts.append("a photo of "+("an " if noun[0] in "aeiou" else "a ")+noun)
    return masks,prompts


def source(path):
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError("Expect region_based.py at the fixed MultiDiffusion revision")
    return p


class InitialLatent:
    """Bind the one initial draw to the issuer's fixed input, with all other RNG calls unchanged."""

    def __init__(self, torch, latent):
        self.framework = torch
        self.latent = latent
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.framework, name)

    def randn(self, shape, *, device):
        if self.calls or tuple(shape)!=(1,4,64,64) or self.latent.shape!=(4,64,64):
            raise ValueError("Unexpected latent injection")
        self.calls += 1
        return self.framework.as_tensor(self.latent,device=device,dtype=self.framework.float32)[None].clone()


class RegionGenerator:
    def __init__(self, path):
        if os.environ.get("PILOTBIND_REMOTE")!="1":
            raise RuntimeError("Use the authorized experiment host")
        import torch
        if torch.cuda.device_count()!=1 or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
            raise RuntimeError("One GPU selected by UUID is required")
        spec = importlib.util.spec_from_file_location("public_region",source(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        self.renderer = module.MultiDiffusion(
            torch.device("cuda"), sd_version="2.1", hf_key=os.environ["PILOTBIND_SD21"])

    def generate(self, meta, latent, seed):
        m = self.module
        masks, prompts = layout(meta)
        if not np.isfinite(latent).all():
            raise ValueError("Nonfinite input")
        m.seed_everything(seed)
        binding = InitialLatent(m.torch, latent)
        with patch.object(m,"torch",binding):
            image = self.renderer.generate(
                binding.from_numpy(masks).to("cuda"), prompts, [""]*len(prompts), height=512,
                width=512, num_inference_steps=50, guidance_scale=7.5, bootstrapping=BOOTSTEPS)
        if binding.calls!=1 or image.size!=(512,512) or image.mode!="RGB":
            raise ValueError("Region generation failed")
        return image
