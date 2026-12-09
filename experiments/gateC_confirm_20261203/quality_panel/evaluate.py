"""Cache pinned FID/CLIP feature exports and evaluate paired quality across seeds."""

import argparse
import hashlib
import json
from io import BytesIO
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import linalg, stats

from ..stageC2_pgd_pc import config_sha256, file_sha256
from .build_manifest import PANEL_SIZES, read_json, write_json


METRIC_CONFIG = {
    "fid": {
        "extractor": "pytorch-fid==0.3.0", "model": "TensorFlow-compatible Inception-v3",
        "weights": "pt_inception-2015-12-05-6726825d.pth",
        "layer": "pool3", "dimensions": 2048, "dtype": "float32",
        "image_preprocess": "PIL RGB, tensor [0,1], bilinear 299x299 align_corners=False, then 2*x-1",
    },
    "clip": {
        "extractor": "open_clip_torch==2.32.0", "model": "ViT-g-14", "weights": "laion2b_s12b_b42k",
        "weight_file": "open_clip_pytorch_model.safetensors",
        "weight_sha256": "11b3bb58ac0f84f8bce59c4551038a0b288372869e1666ff38224bb71ecc0870",
        "dimensions": 1024, "dtype": "float32",
        "image_preprocess": {
            "mode": "RGB", "size": 224, "resize": "shortest edge, bicubic", "crop": "center",
            "mean": [0.48145466, 0.4578275, 0.40821073], "std": [0.26862954, 0.26130258, 0.27577711],
        },
        "text_preprocess": "Pinned OpenCLIP ViT-g-14 tokenizer, context length 77",
        "score": "mean per-prompt image/text cosine, no temperature or 100x scale",
    },
}
ROLE_METRICS = {"reference_fid": "fid", "generated_fid": "fid", "clip_text": "clip", "clip_image": "clip"}


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def cache_path(root, manifest_sha, config_sha, weight_sha, request_sha):
    # Combine the full digests without imposing four long path components on Windows.
    key = config_sha256([sha(manifest_sha), sha(config_sha), sha(weight_sha), sha(request_sha)])
    return root / f"{key}.npz"


def manifest_rows(manifest):
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported quality manifest schema")
    coco, sdp = manifest["coco"], manifest["sdp"]
    if coco["n"] != len(coco["rows"]) or coco["n"] != PANEL_SIZES[manifest["quality_panel"]]:
        raise ValueError("Unexpected COCO cohort size")
    if not ((sdp["status"] == "ready" and sdp["n"] == len(sdp["rows"]) == 1000)
            or (sdp["status"] == "pending" and sdp["n"] == 0 and sdp["rows"] == [])):
        raise ValueError("Unexpected SDP cohort")
    panels = {"COCO": coco["rows"], **({"SDP": sdp["rows"]} if sdp["rows"] else {})}
    for dataset, rows in panels.items():
        ids = [r["sample_id"] for r in rows]
        if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError(f"Invalid {dataset} sample IDs")
        if any(not isinstance(r["prompt"], str) or not r["prompt"].strip() for r in rows):
            raise ValueError(f"Invalid {dataset} prompts")
    return panels


def validate_request(request, panels, role, weight_sha):
    if request["role"] != role or role not in ROLE_METRICS:
        raise ValueError("Unexpected feature role")
    metric = ROLE_METRICS[role]
    if request["preprocess_config_sha256"] != config_sha256(METRIC_CONFIG[metric]):
        raise ValueError("Extractor or preprocessing pin differs")
    if request["weight_sha256"] != weight_sha or METRIC_CONFIG[metric].get("weight_sha256", weight_sha) != weight_sha:
        raise ValueError("Feature export checkpoint differs")
    sha(request["feature_export_sha256"])
    dataset = request["dataset"]
    if metric == "fid" and dataset != "COCO":
        raise ValueError("FID is only defined for the COCO reference panel")
    reference = panels[dataset]
    expected_ids = [r["sample_id"] for r in reference]
    rows = request["inputs"]
    if [r["sample_id"] for r in rows] != expected_ids:
        raise ValueError("Feature request IDs or order differ from the frozen panel")
    for row, ref in zip(rows, reference):
        digest = sha(row["input_sha256"])
        if role == "reference_fid":
            expected = sha(ref["reference_sha256"])
        elif role == "clip_text":
            expected = hashlib.sha256(ref["prompt"].encode()).hexdigest()
        else:
            continue
        if digest != expected:
            raise ValueError(f"Reference digest differs for {row['sample_id']}")
    if role in ("reference_fid", "clip_text"):
        if request.get("method") is not None or request.get("seed") is not None:
            raise ValueError("Reference features must be shared across methods and seeds")
    elif (not isinstance(request.get("method"), str) or not request["method"]
          or type(request.get("seed")) is not int):
        raise ValueError("Generated features need a method and integer seed")
    return expected_ids


def validate_features(ids, values, expected_ids, role):
    dims = METRIC_CONFIG[ROLE_METRICS[role]]["dimensions"]
    if ids.dtype.kind != "U" or ids.ndim != 1 or ids.tolist() != expected_ids:
        raise ValueError("Feature export IDs differ from the frozen panel")
    if values.dtype.kind != "f" or values.dtype.itemsize != 4 or values.shape != (len(expected_ids), dims):
        raise ValueError(f"{role} requires float32 features with shape ({len(expected_ids)}, {dims})")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite feature values")
    return np.ascontiguousarray(values, dtype="<f4")


def cache_features(manifest_path, request_path, features_path, weights_path, cache_dir):
    manifest_sha = file_sha256(manifest_path)
    panels = manifest_rows(read_json(manifest_path))
    request = read_json(request_path)
    if request["manifest_sha256"] != manifest_sha:
        raise ValueError("Feature request references a different manifest")
    weight = sha(request["weight_sha256"])
    role = request["role"]
    expected = validate_request(request, panels, role, weight)
    if file_sha256(weights_path) != weight:
        raise ValueError("Local checkpoint SHA-256 differs from the pin")
    raw = features_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != request["feature_export_sha256"]:
        raise ValueError("Feature export SHA-256 differs from its request")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        values = validate_features(archive["sample_ids"], archive["features"], expected, role)
    request_sha = config_sha256(request)
    path = cache_path(cache_dir, manifest_sha, request["preprocess_config_sha256"], weight, request_sha)
    metadata = {"request": request, "feature_sha256": hashlib.sha256(values.tobytes()).hexdigest()}
    if path.exists():
        load_features(cache_dir, manifest_sha, panels, weight, role, request_sha)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w+b", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            np.savez(stream, metadata=json.dumps(metadata, sort_keys=True), sample_ids=np.asarray(expected),
                     features=values)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def load_features(root, manifest_sha, panels, weight, role, request_sha):
    config = config_sha256(METRIC_CONFIG[ROLE_METRICS[role]])
    path = cache_path(root, manifest_sha, config, weight, request_sha)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        request = metadata["request"]
        if request["manifest_sha256"] != manifest_sha or config_sha256(request) != request_sha:
            raise ValueError("Feature cache request fingerprint differs")
        expected = validate_request(request, panels, role, weight)
        values = validate_features(archive["sample_ids"], archive["features"], expected, role)
        if metadata["feature_sha256"] != hashlib.sha256(values.tobytes()).hexdigest():
            raise ValueError("Feature cache content digest differs")
    return request, values


def moments(features):
    values = features.astype(np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("FID requires at least two feature vectors per distribution")
    mean = values.mean(axis=0)
    centered = values - mean
    return mean, centered.T @ centered / (len(values) - 1)


def positive_eigenvalues(values):
    floor = np.finfo(np.float64).eps * 64 * len(values) * max(1.0, float(np.max(abs(values))))
    if np.min(values) < -floor:
        raise ValueError("FID covariance has materially negative eigenvalues")
    return np.maximum(values, 0)


def reference_fid_moments(features):
    mean, covariance = moments(features)
    values, vectors = linalg.eigh(covariance)
    root = (vectors * np.sqrt(positive_eigenvalues(values))) @ vectors.T
    return mean, float(np.trace(covariance)), root


def fid_score(reference, generated):
    ref_mean, ref_trace, ref_root = reference
    if len(generated) < generated.shape[1]:
        if len(generated) < 2:
            raise ValueError("FID requires at least two feature vectors per distribution")
        values = generated.astype(np.float64)
        mean = values.mean(axis=0)
        factor = (values - mean) / math.sqrt(len(values) - 1)
        trace = float(np.sum(factor ** 2))
        projected = factor @ ref_root
        # A.T @ A and A @ A.T have the same nonzero eigenvalues.
        middle = projected @ projected.T
    else:
        mean, covariance = moments(generated)
        trace = float(np.trace(covariance))
        middle = ref_root @ covariance @ ref_root
    spectrum = positive_eigenvalues(linalg.eigvalsh((middle + middle.T) / 2))
    squared_mean = float(np.sum((mean - ref_mean) ** 2))
    score = squared_mean + ref_trace + trace - 2 * float(np.sqrt(spectrum).sum())
    # Rank-deficient covariance products can yield roundoff close to zero.
    if score < -1e-7 * max(1.0, ref_trace + trace + squared_mean):
        raise ValueError("FID is materially negative")
    return max(0.0, score)


def clip_score(image, text):
    image, text = image.astype(np.float64), text.astype(np.float64)
    if image.shape != text.shape or image.ndim != 2 or len(image) == 0:
        raise ValueError("CLIP image and text features must have matched rows")
    ni, nt = np.linalg.norm(image, axis=1), np.linalg.norm(text, axis=1)
    if (ni <= 0).any() or (nt <= 0).any():
        raise ValueError("CLIP cosine is undefined for zero-norm vectors")
    return float(np.mean(np.einsum("ij,ij->i", image, text) / (ni * nt)))


def paired_interval(baseline, candidate, seeds, *, direction, margin=None):
    if direction not in ("lower", "higher"):
        raise ValueError("Unknown quality metric direction")
    if len(seeds) < 2 or len(seeds) != len(set(seeds)) or set(baseline) != set(candidate) or set(seeds) != set(baseline):
        raise ValueError("Both methods must contain the exact same distinct seeds")
    values = np.array([(baseline[seed], candidate[seed]) for seed in seeds], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite paired seed metric")
    difference = values[:, 1] - values[:, 0]
    center = float(difference.mean())
    radius = float(stats.t.ppf(0.975, len(seeds) - 1) * difference.std(ddof=1) / math.sqrt(len(seeds)))
    lo, hi = center - radius, center + radius
    out = {
        "n_seeds": len(seeds), "direction": direction, "baseline_mean": float(values[:, 0].mean()),
        "candidate_mean": float(values[:, 1].mean()), "candidate_minus_baseline": center,
        "ci95": [lo, hi], "interval": "paired two-sided 95% Student t interval across seeds",
        "by_seed": [{"seed": seed, "baseline": float(b), "candidate": float(c), "difference": float(c - b)}
                    for seed, (b, c) in zip(seeds, values)],
    }
    if margin is not None:
        if type(margin) not in (float, int) or not math.isfinite(margin) or margin < 0:
            raise ValueError("Noninferiority margin must be a finite nonnegative magnitude")
        out["noninferiority_margin"] = margin
        out["noninferiority_pass"] = hi <= margin if direction == "lower" else lo >= -margin
    return out


def evaluate(manifest_path, plan_path, cache_dir):
    manifest_sha = file_sha256(manifest_path)
    manifest = read_json(manifest_path)
    panels = manifest_rows(manifest)
    plan = read_json(plan_path)
    if plan["manifest_sha256"] != manifest_sha:
        raise ValueError("Quality plan references a different manifest")
    seeds, baseline, candidate = plan["seeds"], plan["baseline"], plan["candidate"]
    if (any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds) or len(seeds) < 2
            or (manifest["quality_panel"] == "coco4998" and len(seeds) != 10)):
        raise ValueError("Use distinct seeds, ten for the COCO 4,998 panel")
    if baseline == candidate or any(not isinstance(x, str) or not x for x in (baseline, candidate)):
        raise ValueError("Quality plan needs two distinct methods")
    if set(plan["generated"]) != {baseline, candidate} or set(plan["references"]) != set(panels):
        raise ValueError("Quality plan methods or dataset references do not match the frozen panel")
    weight = {key: sha(plan["weight_sha256"][key]) for key in METRIC_CONFIG}
    margins = plan.get("noninferiority_margins", {})
    names = {"coco_fid": "lower", "coco_clip": "higher", **({"sdp_clip": "higher"} if "SDP" in panels else {})}
    if not isinstance(margins, dict) or not margins.keys() <= names.keys():
        raise ValueError("Unknown quality noninferiority margin")
    for margin in margins.values():
        if type(margin) not in (float, int) or not math.isfinite(margin) or margin < 0:
            raise ValueError("Noninferiority margins must be finite nonnegative magnitudes")

    def load(dataset, role, key, method=None, seed=None):
        request, features = load_features(
            cache_dir, manifest_sha, panels, weight[ROLE_METRICS[role]], role, key,
        )
        if (request["dataset"], request.get("method"), request.get("seed")) != (dataset, method, seed):
            raise ValueError("Cache object has the wrong dataset, method or seed")
        return request, features

    ref = plan["references"]
    text = {d: load(d, "clip_text", ref[d]["clip_text"])[1] for d in panels}
    fid_ref = reference_fid_moments(load("COCO", "reference_fid", ref["COCO"]["fid"])[1])
    scores = {name: {method: {} for method in (baseline, candidate)} for name in names}
    for method in (baseline, candidate):
        groups = plan["generated"][method]
        if set(groups) != {str(s) for s in seeds}:
            raise ValueError(f"{method} does not contain the exact paired seed cohort")
        for seed in seeds:
            group = groups[str(seed)]
            if set(group) != set(panels):
                raise ValueError(f"{method} seed {seed} does not contain the expected dataset panels")
            for dataset in panels:
                refs = group[dataset]
                clip_request, image = load(dataset, "clip_image", refs["clip_image"], method, seed)
                scores[f"{dataset.lower()}_clip"][method][seed] = clip_score(image, text[dataset])
                if dataset == "COCO":
                    fid_request, features = load(dataset, "generated_fid", refs["fid"], method, seed)
                    if fid_request["inputs"] != clip_request["inputs"]:
                        raise ValueError("FID and CLIP must score the same generated COCO images")
                    scores["coco_fid"][method][seed] = fid_score(fid_ref, features)
    return {
        "schema_version": 1, "manifest_sha256": manifest_sha, "evaluation_plan_sha256": file_sha256(plan_path),
        "baseline": baseline, "candidate": candidate, "dataset_sizes": {k: len(v) for k, v in panels.items()},
        "checkpoint_sha256": weight,
        "preprocess_config_sha256": {metric: config_sha256(v) for metric, v in METRIC_CONFIG.items()},
        "metrics": {
            name: paired_interval(scores[name][baseline], scores[name][candidate], seeds,
                                  direction=direction, margin=margins.get(name))
            for name, direction in names.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache", help="Validate and cache a pinned offline feature export")
    for name in ("manifest", "request", "features", "weights", "cache-dir"):
        cache.add_argument(f"--{name}", type=Path, required=True)
    run = commands.add_parser("evaluate", help="Audit cached features and report paired FID/CLIP")
    for name in ("manifest", "plan", "cache-dir", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    commands.add_parser("pins", help="Print feature contracts and their SHA-256 digests")
    args = parser.parse_args(argv)
    try:
        if args.command == "cache":
            print(cache_features(args.manifest, args.request, args.features, args.weights, args.cache_dir))
        elif args.command == "evaluate":
            write_json(args.out, evaluate(args.manifest, args.plan, args.cache_dir))
        else:
            print(json.dumps({k: {"sha256": config_sha256(v), **v} for k, v in METRIC_CONFIG.items()}, indent=2))
    except (OSError, ValueError, KeyError, TypeError, linalg.LinAlgError) as error:
        print(f"Quality evaluation refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
