"""Offline quality extractors, content-addressed features, and paired summaries."""

import hashlib
from importlib import import_module
from io import BytesIO
from itertools import islice
import math
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..stageC2_pgd_pc import config_sha256, file_sha256
from .evaluate import METRIC_CONFIG, ROLE_METRICS, cache_path, validate_features


FID_WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
FID_SOURCE = {
    "__init__.py": "df0544b36403ffb39c4e50fdedc65d09e8b37768546c927419e20ef304088eb9",
    "inception.py": "5c5af6e5f71dfdad17d85c3b87b6751c0cc515ca8e389ae90211573e520abf17",
}
DEFAULT_CLIP_BACKEND = "transformers_vitl14"
CLIP_BACKENDS = (DEFAULT_CLIP_BACKEND, "openclip_vitg14")
CLIP_MODEL_FILES = ("config.json", "merges.txt", "model.safetensors", "preprocessor_config.json",
                    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")
TRANSFORMERS_CLIP_CONFIG = {
    "extractor": "transformers.CLIPModel", "model": "openai/clip-vit-large-patch14",
    "dimensions": 768, "dtype": "float32",
    "image_preprocess": "Stage 6A CLIPProcessor on PIL RGB using the local preprocessor config",
    "text_preprocess": "Stage 6A CLIPProcessor with padding, truncation and max_length=77",
    "score": "L2-normalized image/text embeddings, mean paired dot product without logit scaling",
}


def verified_fid_weights(path):
    if not path.is_file():
        raise ValueError(f"Missing FID weights: {path}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != FID_WEIGHTS_SHA256:
        raise ValueError(f"FID weights SHA-256 mismatch: {path}")
    return content


def verify_fid_library(lib):
    if not lib.is_absolute() or not lib.is_dir():
        raise ValueError(f"Use an absolute pytorch-fid library directory: {lib}")
    for name, digest in FID_SOURCE.items():
        path = lib / "pytorch_fid" / name
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Expected released pytorch-fid 0.3.0 source: {path}")


def import_fid_inception(lib):
    verify_fid_library(lib)
    modules = {"pytorch_fid": "__init__.py", "pytorch_fid.inception": "inception.py"}
    for name, file in modules.items():
        if name in sys.modules and Path(getattr(sys.modules[name], "__file__", "") or "").resolve() != (
                lib / "pytorch_fid" / file).resolve():
            raise ValueError(f"{name} is already loaded from outside {lib}")
    sys.path.insert(0, str(lib))
    try:
        inception = import_module("pytorch_fid.inception")
    finally:
        sys.path.pop(0)
    if Path(inception.__file__).resolve() != (lib / "pytorch_fid/inception.py").resolve():
        raise ValueError(f"pytorch_fid.inception resolved outside {lib}")
    return inception


def metric_config(metric, clip_backend):
    if metric == "clip" and clip_backend == DEFAULT_CLIP_BACKEND:
        return TRANSFORMERS_CLIP_CONFIG
    return METRIC_CONFIG[metric]


def validate_p1_features(ids, values, expected_ids, role, clip_backend):
    if ROLE_METRICS[role] != "clip" or clip_backend != DEFAULT_CLIP_BACKEND:
        return validate_features(ids, values, expected_ids, role)
    dims = TRANSFORMERS_CLIP_CONFIG["dimensions"]
    if ids.dtype.kind != "U" or ids.ndim != 1 or ids.tolist() != expected_ids:
        raise ValueError("Feature export IDs differ from the frozen panel")
    if values.dtype.kind != "f" or values.dtype.itemsize != 4 or values.shape != (len(expected_ids), dims):
        raise ValueError(f"{role} requires float32 features with shape ({len(expected_ids)}, {dims})")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite feature values")
    return np.ascontiguousarray(values, dtype="<f4")


def load_rgb(path, expected_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Image digest changed: {path}")
    with Image.open(BytesIO(raw)) as image:
        return image.convert("RGB")


def cached_features(root, role, weight_sha, runtime, inputs, extract, *, clip_backend=DEFAULT_CLIP_BACKEND):
    """Bind feature bytes to the ordered input digests and extractor identity."""
    metric = ROLE_METRICS[role]
    config = config_sha256(metric_config(metric, clip_backend))
    identity = {"schema_version": 2, "role": role, "weight_sha256": weight_sha,
                "config_sha256": config, "clip_backend": clip_backend, "runtime": runtime, "inputs": inputs}
    ids = [row["sample_id"] for row in inputs]
    path = cache_path(root, config_sha256(inputs), config, weight_sha, config_sha256(identity))
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if (archive["identity"].item() != config_sha256(identity)
                    or archive["clip_backend"].item() != clip_backend):
                raise ValueError(f"Feature cache identity differs: {path}")
            elapsed = float(archive["extract_seconds"].item())
            values = validate_p1_features(archive["sample_ids"], archive["features"], ids, role, clip_backend)
            if (archive["feature_sha256"].item() != hashlib.sha256(values.tobytes()).hexdigest()
                    or not math.isfinite(elapsed) or elapsed < 0):
                raise ValueError(f"Feature cache content differs: {path}")
        return values, {"cache_hit": True, "extract_seconds": elapsed, "bytes": path.stat().st_size}

    start = time.perf_counter()
    values = validate_p1_features(np.asarray(ids), extract(), ids, role, clip_backend)
    elapsed = time.perf_counter() - start
    root.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=root, delete=False) as stream:
            tmp = Path(stream.name)
            np.savez(stream, identity=config_sha256(identity), clip_backend=clip_backend,
                     sample_ids=np.asarray(ids), features=values,
                     feature_sha256=hashlib.sha256(values.tobytes()).hexdigest(), extract_seconds=elapsed)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return values, {"cache_hit": False, "extract_seconds": elapsed, "bytes": path.stat().st_size}


def psnr(image_a, image_b):
    a, b = np.asarray(image_a, dtype=np.float64), np.asarray(image_b, dtype=np.float64)
    if a.shape != b.shape or a.shape != (512, 512, 3):
        raise ValueError("PSNR requires paired 512x512 RGB releases")
    mse = float(np.mean((a - b) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def paired_summary(values, draws, *, allow_infinite=False):
    """Bootstrap paired observations by resampling sample indices together."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or values.size != draws.shape[1]:
        raise ValueError("Paired observations and bootstrap sample counts differ")
    if np.isnan(values).any() or np.isneginf(values).any() or (not allow_infinite and np.isinf(values).any()):
        raise ValueError("Invalid paired quality metric")

    def percentiles(xs, probabilities):
        # Inverse empirical CDF avoids inf-inf interpolation.
        ordered = np.sort(xs)
        return [ordered[max(0, math.ceil(float(p) * len(ordered)) - 1)] for p in probabilities]

    def number(value):
        return "Infinity" if value == math.inf else float(value)

    p10, p90 = percentiles(values, (.10, .90))
    ordered = np.sort(values)
    lo, hi = percentiles(values[draws].mean(axis=1), (.025, .975))
    return {"n": len(values), "n_infinite": int(np.isposinf(values).sum()), "mean": number(values.mean()),
            "median": number((ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2),
            "p10": number(p10), "p90": number(p90), "mean_ci95": [number(lo), number(hi)]}


class MetricModels:
    """Load one metric family at a time using verified local checkpoint paths."""

    def __init__(self, paths, torch, clip_backend):
        self.paths = paths
        self.torch = torch
        self.clip_backend = clip_backend

    def inception(self):
        weights = verified_fid_weights(self.paths["fid"])
        inception = import_fid_inception(self.paths["pytorch_fid_lib"])

        def load_local(*_args, **_kwargs):
            return self.torch.load(BytesIO(weights), map_location="cpu", weights_only=True)

        with patch.object(inception, "load_state_dict_from_url", load_local):
            return inception.InceptionV3([inception.InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
                                         resize_input=False, use_fid_inception=True).cuda().eval()

    def fid(self, model, images, batch_size=16):
        from torch.nn.functional import interpolate
        from torchvision.transforms.functional import to_tensor

        def batch_features(batch):
            with self.torch.inference_mode():
                return model(self.torch.cat(batch))[0].flatten(1).float().cpu().numpy()

        values, batch = [], []
        for image in images:
            batch.append(interpolate(to_tensor(image)[None].cuda(), size=(299, 299), mode="bilinear",
                                     align_corners=False))
            if len(batch) == batch_size:
                values.append(batch_features(batch))
                batch.clear()
        if batch:
            values.append(batch_features(batch))
        return np.concatenate(values)

    def clip(self):
        if self.clip_backend == DEFAULT_CLIP_BACKEND:
            return self.transformers_clip()
        return self.openclip()

    def transformers_clip(self):
        from transformers import CLIPModel, CLIPProcessor

        root = str(self.paths["clip"])
        model = CLIPModel.from_pretrained(root, local_files_only=True, use_safetensors=True).cuda().eval()
        processor = CLIPProcessor.from_pretrained(root, local_files_only=True)
        normalize = self.torch.nn.functional.normalize

        def encode_image(images):
            inputs = processor(images=images, return_tensors="pt").to("cuda")
            return normalize(model.get_image_features(**inputs), dim=-1)

        def encode_text(text):
            inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
            return normalize(model.get_text_features(**inputs), dim=-1)

        return encode_image, encode_text

    def openclip(self):
        import open_clip
        from torchvision import transforms

        pin = METRIC_CONFIG["clip"]
        model = open_clip.create_model(pin["model"], pretrained=str(self.paths["clip"]),
                                       device="cpu", require_pretrained=True).cuda().eval()
        cfg = pin["image_preprocess"]
        preprocess = transforms.Compose([
            transforms.Resize(cfg["size"], interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(cfg["size"]), transforms.ToTensor(),
            transforms.Normalize(cfg["mean"], cfg["std"]),
        ])
        tokenize = open_clip.get_tokenizer(pin["model"])

        def encode_image(images):
            return model.encode_image(self.torch.stack([preprocess(image) for image in images]).cuda())

        def encode_text(text):
            return model.encode_text(tokenize(text).cuda())

        return encode_image, encode_text

    def clip_features(self, encode, inputs, batch_size=8):
        values, items = [], iter(inputs)
        with self.torch.inference_mode():
            while batch := list(islice(items, batch_size)):
                values.append(encode(batch).float().cpu().numpy())
        return np.concatenate(values)

    def lpips(self):
        import lpips

        torch = self.torch
        model = lpips.LPIPS(net="alex", pnet_rand=True, pretrained=False, verbose=False)
        trunk = torch.load(self.paths["alexnet"], map_location="cpu", weights_only=True)
        model.net.load_state_dict({name: trunk[f"features.{name.split('.', 1)[1]}"]
                                   for name in model.net.state_dict()}, strict=True)
        linear = torch.load(self.paths["lpips_linear"], map_location="cpu", weights_only=True)
        for i, layer in enumerate(model.lins):
            layer.load_state_dict({"model.1.weight": linear[f"lin{i}.model.1.weight"]}, strict=True)
        return model.cuda().eval()

    def lpips_distance(self, model, image, reference):
        from torchvision.transforms.functional import to_tensor

        with self.torch.inference_mode():
            return float(model(to_tensor(image)[None].cuda(), to_tensor(reference)[None].cuda(),
                               normalize=True).item())
