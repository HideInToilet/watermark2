"""Offline quality extractors, content-addressed features, and paired summaries."""

import hashlib
from io import BytesIO
import math
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..stageC2_pgd_pc import config_sha256
from .evaluate import METRIC_CONFIG, ROLE_METRICS, cache_path, validate_features


def load_rgb(path, expected_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Image digest changed: {path}")
    with Image.open(BytesIO(raw)) as image:
        return image.convert("RGB")


def cached_features(root, role, weight_sha, runtime, inputs, extract):
    """Bind feature bytes to the ordered input digests and extractor identity."""
    metric = ROLE_METRICS[role]
    config = config_sha256(METRIC_CONFIG[metric])
    identity = {"schema_version": 1, "role": role, "weight_sha256": weight_sha,
                "config_sha256": config, "runtime": runtime, "inputs": inputs}
    ids = [row["sample_id"] for row in inputs]
    path = cache_path(root, config_sha256(inputs), config, weight_sha, config_sha256(identity))
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["identity"].item() != config_sha256(identity):
                raise ValueError(f"Feature cache identity differs: {path}")
            elapsed = float(archive["extract_seconds"].item())
            values = validate_features(archive["sample_ids"], archive["features"], ids, role)
            if (archive["feature_sha256"].item() != hashlib.sha256(values.tobytes()).hexdigest()
                    or not math.isfinite(elapsed) or elapsed < 0):
                raise ValueError(f"Feature cache content differs: {path}")
        return values, {"cache_hit": True, "extract_seconds": elapsed, "bytes": path.stat().st_size}

    start = time.perf_counter()
    values = validate_features(np.asarray(ids), extract(), ids, role)
    elapsed = time.perf_counter() - start
    root.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=root, delete=False) as stream:
            tmp = Path(stream.name)
            np.savez(stream, identity=config_sha256(identity), sample_ids=np.asarray(ids), features=values,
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

    def __init__(self, paths, torch):
        self.paths = paths
        self.torch = torch

    def inception(self):
        from pytorch_fid import inception

        def load_local(*_args, **_kwargs):
            return self.torch.load(self.paths["fid"], map_location="cpu", weights_only=True)

        with patch.object(inception, "load_state_dict_from_url", load_local):
            return inception.InceptionV3([inception.InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
                                         resize_input=False).cuda().eval()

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
        return model, preprocess, open_clip.get_tokenizer(pin["model"])

    def clip_features(self, encode, preprocess_batch, inputs, batch_size=8):
        with self.torch.inference_mode():
            return np.concatenate([
                encode(preprocess_batch(inputs[i:i + batch_size]).cuda()).float().cpu().numpy()
                for i in range(0, len(inputs), batch_size)
            ])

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
