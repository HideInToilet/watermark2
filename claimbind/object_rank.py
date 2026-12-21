"""Check grounded objects by ranking a fixed vocabulary without the claimed name as a hint."""
from __future__ import annotations

import os
import sys

import numpy as np

from claimbind.relation32 import OBJECTS
from claimbind.verifier import _crop_with_padding

TEMPLATES = ("a photo of a {}.", "a close-up photo of a {}.", "a photo of the {}.")
LIMIT = 3


def position(scores, cls):
    s = np.asarray(scores, dtype=float)
    if s.shape != (len(OBJECTS),) or not np.isfinite(s).all():
        raise ValueError("Expected one finite score per object")
    i = OBJECTS.index(cls)
    # Count all ties against the claim.
    return int(np.sum(s >= s[i]))


def accepts(items, limit=LIMIT, exact=False):
    """A supplement to the existing decision. Preserve the original detections and crops."""
    if not items or type(limit) is not int or not 1 <= limit <= len(OBJECTS):
        raise ValueError("Expected checks and a positive rank cutoff")
    for item in items:
        if item["kind"] == "count":
            if exact and not item["exact_count"]:
                return False
        else:
            rank = item["rank"]
            if rank is None:
                return False
            if type(rank) is not int or not 1 <= rank <= len(OBJECTS):
                raise ValueError("Invalid object rank")
            if rank > limit:
                return False
    return True


class ObjectRank:
    """Unconditional CLIP category ranking in the box used for the original decision."""

    def __init__(self, device="cpu"):
        if sys.platform != "linux" or os.environ.get("PILOTBIND_REMOTE") != "1":
            raise RuntimeError("Use the authorized remote research host")
        if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU runs require no visible devices")
        if device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
            raise RuntimeError("Select one authorized GPU by UUID")
        if device not in ("cpu", "cuda"):
            raise ValueError("Invalid device")
        import torch
        from transformers import CLIPModel, CLIPProcessor
        if device == "cuda" and torch.cuda.device_count() != 1:
            raise RuntimeError("One visible device required")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        root = os.environ["PILOTBIND_CLIP"]
        self.torch = torch
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(root, local_files_only=True)
        self.net = CLIPModel.from_pretrained(root, local_files_only=True, use_safetensors=True,
                                             torch_dtype=torch.float32).eval().to(device)
        with torch.inference_mode():
            vectors = []
            for template in TEMPLATES:
                inputs = self.proc(text=[template.format(o) for o in OBJECTS],
                                   padding=True, return_tensors="pt")
                v = self.net.get_text_features(**inputs.to(device))
                vectors.append(torch.nn.functional.normalize(v, dim=1))
            self.text = torch.nn.functional.normalize(torch.stack(vectors).mean(0), dim=1)

    def score(self, crops):
        if not crops:
            return np.empty((0,len(OBJECTS)), dtype=np.float32)
        with self.torch.inference_mode():
            batch = self.proc(images=crops, return_tensors="pt")
            v = self.net.get_image_features(**batch.to(self.device))
            v = self.torch.nn.functional.normalize(v, dim=1)
            scores = (v @ self.text.T).cpu().numpy()
        if scores.shape != (len(crops), len(OBJECTS)) or not np.isfinite(scores).all():
            raise ValueError("Bad CLIP similarities")
        return scores


def crop(image, box):
    return _crop_with_padding(image, box, pad_frac=0.08)
