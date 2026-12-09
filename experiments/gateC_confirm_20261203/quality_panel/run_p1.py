"""Run the disjoint COCO quality panel on an authorized offline GPU.

The asset lock pins the chosen CLIP backend, FID, AlexNet, LPIPS linear weights,
and the generation assets. Directory digests hash sorted
"<file SHA-256>  <POSIX relative filename>\n" records.
"""

import argparse
from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

from tools.repo_policy.policy import COMPUTE_POLICY, validate_env_offline_contract

from ..stageC2_pgd_pc import config_sha256, file_sha256
from .build_manifest import DEFAULT_SELECTION_SEED, build_manifest, read_json, write_json
from .evaluate import METRIC_CONFIG, clip_score, fid_score, reference_fid_moments, sha
from .p1_generation import ARMS, Generator, gate_c_module, measure, paired_rows, release_checkpoint
from .p1_metrics import (CLIP_BACKENDS, CLIP_MODEL_FILES, DEFAULT_CLIP_BACKEND, FID_SOURCE, FID_WEIGHTS_SHA256,
                         MetricModels, cached_features, load_rgb, metric_config, paired_summary, psnr,
                         verified_fid_weights, verify_fid_library)


BATCH = {"fid": 16, "clip": 8}
BOOTSTRAP_SEED = 2026120601
BOOTSTRAP_DRAWS = 2000


def tree_sha256(path, names=None):
    if not path.is_dir():
        raise ValueError(f"Missing asset directory: {path}")
    files = sorted(names if names is not None else (
        p.relative_to(path).as_posix() for p in path.rglob("*") if not p.is_dir()))
    if not files:
        raise ValueError(f"Empty asset tree: {path}")
    return hashlib.sha256("".join(f"{file_sha256(path / name)}  {name}\n" for name in files).encode()).hexdigest()


def check_assets(lock, host_paths, *, fid_weights, fid_lib, clip_backend, clip_model_dir):
    custom = {key: Path(lock["paths"][key]) for key in ("alexnet", "lpips_linear")}
    custom["fid"] = fid_weights
    custom["clip"] = clip_model_dir if clip_backend == DEFAULT_CLIP_BACKEND else Path(lock["paths"]["clip"])
    fixed = {"sd21": host_paths["sd21"], "sscd": host_paths["sscd"], "projections": host_paths["projs"],
             "dino": host_paths["sembind_dir"] / "dinov2-giant",
             "masker": host_paths["sembind_dir"] / "sembind_masker.pth",
             "sembind_source": host_paths["sembind_code"] / "model.py"}
    paths = {**custom, **fixed}
    pins = lock["sha256"]
    if pins.keys() != paths.keys():
        raise ValueError("The asset lock must pin every P1 model and projection")
    if lock.get("clip_backend", "openclip_vitg14") != clip_backend:
        raise ValueError("The asset lock must match --clip-backend")
    if clip_backend == "openclip_vitg14":
        if pins["clip"] != METRIC_CONFIG["clip"]["weight_sha256"] or paths["clip"].suffix != ".safetensors":
            raise ValueError("OpenCLIP asset must be the frozen ViT-g-14 safetensors checkpoint")
    if pins["fid"] != FID_WEIGHTS_SHA256:
        raise ValueError("The asset lock must pin the full released FID weights SHA-256")
    if not sha(pins["alexnet"]).startswith("7be5be79"):
        raise ValueError("LPIPS must use the released ImageNet AlexNet backbone")
    if pins["masker"] != "85f98477bc5c3ae37d429b527d852384fefe70a4c69b25b483759635f3e9ebfd":
        raise ValueError("Tripwire AppD must use the released SemBind masker")
    for name, path in paths.items():
        if not path.is_absolute():
            raise ValueError(f"Use an absolute path for {name}")
    verified_fid_weights(fid_weights)
    verify_fid_library(fid_lib)
    for name, path in paths.items():
        if name == "fid":
            continue
        if name == "clip" and clip_backend == DEFAULT_CLIP_BACKEND:
            digest = tree_sha256(path, CLIP_MODEL_FILES)
        elif name in ("sd21", "dino"):
            digest = tree_sha256(path)
        else:
            digest = file_sha256(path)
        if digest != sha(pins[name]):
            raise ValueError(f"{name} SHA-256 mismatch: {path}")
    return {**paths, "pytorch_fid_lib": fid_lib}, pins


def isolated_output(path, host):
    output = path.resolve()
    allowed = Path(host.workspace_root) / "gateD_quality_panel"
    if allowed.resolve() != allowed or not output.is_relative_to(allowed) or output == allowed:
        raise ValueError(f"Place P1 output under {allowed}")
    if (allowed.exists() and allowed.stat().st_uid != os.getuid()
            or output.exists() and output.stat().st_uid != os.getuid()):
        raise ValueError(f"P1 output directory belongs to a different user: {output}")
    return output


def runtime_versions(clip_backend):
    names = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "safetensors", "galois", "ldpc",
             "numpy", "scipy", "Pillow", "tokenizers", "lpips")
    expected_versions = {"lpips": "0.1.4"}
    if clip_backend == "openclip_vitg14":
        names += ("open_clip_torch",)
        expected_versions["open_clip_torch"] = "2.32.0"
    actual = {name: version(name) for name in names}
    for name, expected in expected_versions.items():
        if actual[name] != expected:
            raise ValueError(f"Expected {name}=={expected}, found {actual[name]}")
    return {**actual, "pytorch-fid": "0.3.0"}


def require_idle_gpu(slot, expected):
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "-i", str(slot), fields,
                                        "--format=csv,noheader,nounits"], text=True).strip()

    seen_uuid, util = (field.strip() for field in query("--query-gpu=uuid,utilization.gpu").split(","))
    if seen_uuid != expected or int(util) != 0 or query("--query-compute-apps=pid"):
        raise ValueError(f"GPU {slot} is occupied or its UUID differs")


@contextmanager
def run_lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / ".p1.lock").open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def panel_key(root, core):
    path = root / ".p1-key"
    if not path.exists():
        if (root / "run.json").exists() or (root / "releases").exists():
            raise ValueError("P1 run state exists without its original key")
        tmp = None
        try:
            with NamedTemporaryFile(dir=root, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(secrets.token_bytes(32))
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    secret = path.read_bytes()
    if path.is_symlink() or len(secret) != 32 or path.stat().st_mode & 0o077:
        raise ValueError("Invalid permissions or size for the private P1 run key")
    return core.BlindGSPP.keygen_fresh("quality_panel_p1", secret_entropy=secret), file_sha256(path)


def extract_quality(cache, image_dir, manifest, rows, releases, paths, identity, torch):
    clip_backend = identity["clip_backend"]
    models = MetricModels(paths, torch, clip_backend)
    scores = {arm: {} for arm in ARMS}
    versions = identity["runtime"]
    clip_deps = ("transformers", "tokenizers", "safetensors") if clip_backend == DEFAULT_CLIP_BACKEND else (
        "open_clip_torch",)
    dependencies = {"fid": ("pytorch-fid",), "clip": clip_deps}
    common = {"gpu_model": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
              "extractor_sha256": identity["code"]["p1_metrics.py"]}
    stages = {}

    def stage(label, action):
        value, stages[label] = measure(torch, action)
        return value

    def features(role, metric, inputs, compute):
        runtime = {k: versions[k] for k in ("torch", "torchvision", "Pillow", *dependencies[metric])}
        return cached_features(cache, role, identity["weights"][metric],
                               {**common, "versions": runtime, "batch": BATCH[metric]}, inputs, compute,
                               clip_backend=clip_backend)

    def release_images(arm):
        return (load_rgb(record["path"], record["sha256"]) for record in releases[arm])

    fid = None
    def fid_model():
        nonlocal fid
        if fid is None:
            fid = stage("fid_model_load", models.inception)
        return fid

    reference = manifest["fid_reference"]["rows"]
    fid_reference, reference_cache = stage("fid_reference", lambda: features(
        "reference_fid", "fid", reference, lambda: models.fid(
            fid_model(), (load_rgb(image_dir / r["reference_file"], r["reference_sha256"]) for r in reference),
            BATCH["fid"])))
    ref_moments = stage("fid_reference_moments", lambda: reference_fid_moments(fid_reference))
    inputs = {arm: [{"sample_id": row["sample_id"], "sha256": record["sha256"]}
                    for row, record in zip(rows, releases[arm])] for arm in ARMS}
    for arm in ARMS:
        generated, stats = stage(f"{arm}/fid_features", lambda: features(
            "generated_fid", "fid", inputs[arm], lambda: models.fid(fid_model(), release_images(arm), BATCH["fid"])))
        scores[arm]["fid"] = stage(f"{arm}/fid_score", lambda: fid_score(ref_moments, generated))
        scores[arm]["fid_features"] = stats
    del fid, fid_reference, ref_moments
    torch.cuda.empty_cache()

    clip = None
    def clip_model():
        nonlocal clip
        if clip is None:
            clip = stage("clip_model_load", models.clip)
        return clip

    def text_features():
        _, encode = clip_model()
        return models.clip_features(encode, [r["prompt"] for r in rows], BATCH["clip"])

    def image_features(arm):
        encode, _ = clip_model()
        return models.clip_features(encode, release_images(arm), BATCH["clip"])

    text_inputs = [{"sample_id": r["sample_id"], "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()}
                   for r in rows]
    text, text_cache = stage("clip_text", lambda: features("clip_text", "clip", text_inputs, text_features))
    for arm in ARMS:
        image, stats = stage(f"{arm}/clip_image", lambda: features(
            "clip_image", "clip", inputs[arm], lambda: image_features(arm)))
        scores[arm]["clip_score"] = clip_score(image, text)
        scores[arm]["clip_features"] = stats
    del clip
    torch.cuda.empty_cache()

    lpips = stage("lpips_model_load", models.lpips)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(rows), size=(BOOTSTRAP_DRAWS, len(rows)))
    for arm in ARMS:
        def compare():
            result = {}
            for baseline in ARMS[:2]:
                lp, ps = [], []
                for a, b in zip(releases[arm], releases[baseline]):
                    if a["sha256"] == b["sha256"]:
                        lp.append(0.0)
                        ps.append(float("inf"))
                    else:
                        image, control = (load_rgb(p["path"], p["sha256"]) for p in (a, b))
                        lp.append(models.lpips_distance(lpips, image, control))
                        ps.append(psnr(image, control))
                result[baseline] = {"lpips": paired_summary(lp, draws),
                                    "psnr_db": paired_summary(ps, draws, allow_infinite=True)}
            return result
        scores[arm]["paired_against"] = stage(f"{arm}/paired", compare)
    return scores, stages, {"fid_reference": reference_cache, "clip_text": text_cache}


def artifact_size(root):
    files = [path for path in root.rglob("*") if path.is_file()]
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def smoke_estimate(generation, model_load, stages, caches, clip_backend):
    if (any(arm["generated"] != 8 for arm in generation.values())
            or any(cache["cache_hit"] for cache in caches.values())):
        return {"status": "requires_fresh_smoke"}
    sd21_load = model_load["sd21_and_hashers"]["seconds"]
    clip_load = stages["clip_model_load"]["seconds"]
    shared = sd21_load + clip_load + stages["fid_reference"]["seconds"] + stages["fid_reference_moments"]["seconds"]
    shared += stages["lpips_model_load"]["seconds"]
    text = (stages["clip_text"]["seconds"] - clip_load) * 125
    per_arm = {}
    for arm, row in generation.items():
        variable = row["seconds"] - (sd21_load if arm == ARMS[0] else 0)
        variable += sum(stage["seconds"] for name, stage in stages.items()
                        if name.startswith(arm + "/") and not name.endswith("/fid_score"))
        per_arm[arm] = 125 * variable
    pairs = [(a, b) for a in ARMS for b in ARMS if a < b]
    balanced = min(max(sum(per_arm[a] for a in pair), sum(per_arm[a] for a in ARMS if a not in pair))
                   for pair in pairs)
    clip_dims = metric_config("clip", clip_backend)["dimensions"]
    feature_bytes = 8 * 4 * (len(ARMS) * (2048 + clip_dims) + clip_dims)
    return {"single_gpu_seconds": shared + text + sum(per_arm.values()),
            "two_gpu_seconds_if_both_idle": shared + sd21_load + clip_load + text + balanced,
            "fixed_fid_reference_extract_seconds": max(
                0.0, caches["fid_reference"]["extract_seconds"] - stages["fid_model_load"]["seconds"]),
            "estimated_png_and_feature_bytes": 125 * (sum(row["png_bytes"] for row in generation.values())
                                                       + feature_bytes)
            + caches["fid_reference"]["bytes"],
            "assumptions": "125x cold 8-row generation, extraction, pairing and PNG sizes. Both GPUs match the smoke GPU "
                           "throughput with balanced arms and shared reference/text work. FID scoring growth and "
                           "production IO contention are unmeasured."}


def run(args):
    host = COMPUTE_POLICY.hosts[args.host]
    if args.gpu not in host.authorized_gpu_uuids:
        raise ValueError(f"Host {args.host} permits GPUs {sorted(host.authorized_gpu_uuids)}, got {args.gpu}")
    expected_uuid = host.authorized_gpu_uuids[args.gpu]
    errors = validate_env_offline_contract(os.environ, host, {args.gpu: expected_uuid})
    if os.environ.get("CUDA_VISIBLE_DEVICES") != expected_uuid:
        errors.append(f"CUDA_VISIBLE_DEVICES must explicitly be {expected_uuid}")
    if errors:
        raise ValueError(", ".join(errors))
    if (not sys.platform.startswith("linux") or not Path(host.workspace_root).is_dir()
            or (host.primary_python and Path(sys.executable) != Path(host.primary_python))):
        raise ValueError(f"Run P1 with the authorized host {args.host} Linux environment")
    os.environ.setdefault("HF_HOME", host.hf_home)
    core = gate_c_module("gateC_core")
    if core.detect_host_profile() != args.host:
        raise ValueError(f"Active Gate C assets are for a different host than {args.host}")
    c1 = gate_c_module("stageC1_confirm100_runner")
    if not core.HAS_PRC_DEPS:
        raise ValueError("Gate C PRC dependencies failed to import")
    clip_backend = args.clip_backend
    if args.clip_model_dir and clip_backend != DEFAULT_CLIP_BACKEND:
        raise ValueError("--clip-model-dir requires transformers_vitl14")
    clip_dir = args.clip_model_dir or (Path(host.workspace_root).parent / "genstego_sota_assets/model_weights"
                                      / "mas_grdh/clip/clip-vit-large-patch14-local")
    host_paths = core.get_host_paths(args.host)
    paths, weights = check_assets(read_json(args.asset_lock), host_paths, fid_weights=args.fid_weights,
                                  fid_lib=args.pytorch_fid_lib, clip_backend=clip_backend, clip_model_dir=clip_dir)
    runtime = runtime_versions(clip_backend)
    output = isolated_output(args.output, host)
    feature_cache = isolated_output(args.feature_cache or output / "features", host)
    manifest = build_manifest(args.val_captions, args.train_captions, args.image_dir,
                              host_paths["manifest"], host_paths["proto"], panel="coco1k",
                              seed=DEFAULT_SELECTION_SEED, gate_d_manifest=args.gate_d_manifest)
    with np.load(paths["projections"], allow_pickle=False) as archive:
        projection = np.ascontiguousarray(archive["Q128"], dtype=np.float64)
    if hashlib.sha256(projection.tobytes()).hexdigest() != read_json(
            host_paths["manifest"])["public_projections"]["Q128_sha256"]:
        raise ValueError("Q128 projection differs from the frozen Gate C pin")
    rows = paired_rows(manifest["coco"]["rows"])
    if args.smoke:
        rows = rows[:8]
    source = Path(__file__).resolve().parent
    files = [*source.glob("*.py"), Path(core.__file__), Path(c1.__file__),
             source.parent / "stageC2_pgd_pc.py", source.parents[1] / "gateD_dct128_20261208" / "manifest.py",
             source.parents[2] / "tools/repo_policy/policy.py"]
    code = {p.name: file_sha256(p) for p in files}
    require_idle_gpu(args.gpu, expected_uuid)
    with run_lock(output):
        require_idle_gpu(args.gpu, expected_uuid)
        import torch

        device = core.bind_gpu_by_uuid(expected_uuid)
        torch.cuda.synchronize()
        start = time.perf_counter()
        before = artifact_size(output)
        separate_cache = not feature_cache.is_relative_to(output)
        cache_before = artifact_size(feature_cache) if separate_cache else None
        key, key_sha = panel_key(output, core)
        identity = {"schema_version": 2, "manifest_sha256": config_sha256(manifest), "weights": weights,
                    "clip_backend": clip_backend, "fid_source_sha256": FID_SOURCE,
                    "host": args.host, "gpu_slot": args.gpu, "gpu_uuid": expected_uuid,
                    "key_sha256": key_sha, "runtime": runtime, "code": code,
                    "sampler": {"steps": 50, "width": 512, "height": 512, "guidance_scale": 7.5,
                                "solver_order": 1, "dtype": "float16", "batch": 1,
                                "device_model": torch.cuda.get_device_name()}}
        frozen = output / "run.json"
        panel_path = output / "manifest.json"
        if frozen.exists():
            if read_json(frozen) != identity or read_json(panel_path) != manifest:
                raise ValueError("P1 inputs differ from the frozen output directory")
        else:
            write_json(panel_path, manifest)
            write_json(frozen, identity)
        run_sha = config_sha256(identity)
        generator, model_load = None, {}

        def produce(arm, row):
            nonlocal generator
            if generator is None:
                generator, model_load["sd21_and_hashers"] = measure(
                    torch, lambda: Generator(torch, core, c1, key, projection))
            return generator.generate(arm, row)

        generation, releases = {}, {}
        for arm in ARMS:
            entries, stage = measure(torch, lambda: [
                release_checkpoint(output / "releases", arm, row, run_sha, lambda: produce(arm, row)) for row in rows
            ])
            releases[arm] = [record for record, _ in entries]
            generated = sum(not hit for _, hit in entries)
            peaks = [stage, *model_load.values()] if arm == ARMS[0] and model_load else [stage]
            generation[arm] = {**stage, "generated": generated, "reused": len(rows) - generated,
                               "peak_allocated_bytes": max(p["peak_allocated_bytes"] for p in peaks),
                               "peak_reserved_bytes": max(p["peak_reserved_bytes"] for p in peaks),
                               "png_bytes": sum(record["bytes"] for record, _ in entries)}
        del generator
        gc.collect()
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        scores, stages, caches = extract_quality(feature_cache, args.image_dir, manifest, rows, releases, paths,
                                                identity, torch)
        after = artifact_size(output)
        report = {"schema_version": 2, "status": "complete", "smoke": args.smoke,
                  "clip_backend": clip_backend, "host": args.host, "gpu_slot": args.gpu,
                  "n_paired": len(rows), "pairing": [{"sample_id": r["sample_id"], "seed": r["seed"]} for r in rows],
                  "run_sha256": run_sha, "device": device, "seconds": time.perf_counter() - start,
                  "invalid_values": 0, "ooms": 0, "fid_reference_n": manifest["fid_reference"]["n"],
                  "model_load": model_load, "generation": generation, "scores": scores,
                  "evaluation_stages": stages, "caches": caches,
                  "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS,
                                "unit": "COCO image and matched generation seed", "interval": "percentile for mean"},
                  "artifact_delta_before_report": {k: after[k] - before[k] for k in after},
                  "output_before_report": after, "disk_free_bytes": shutil.disk_usage(output).free}
        if separate_cache:
            cache_after = artifact_size(feature_cache)
            report["shared_cache_delta"] = {k: cache_after[k] - cache_before[k] for k in cache_after}
        if args.smoke:
            report["coco1k_estimate"] = smoke_estimate(generation, model_load, stages, caches, clip_backend)
        name = "smoke.json" if args.smoke else "coco1k.json"
        write_json(output / name, report)
        return output / name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val-captions", "train-captions", "image-dir", "gate-d-manifest", "asset-lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--host", choices=tuple(COMPUTE_POLICY.hosts), default="249")
    parser.add_argument("--gpu", type=int, required=True, help="Authorized physical GPU index for --host")
    parser.add_argument("--pytorch-fid-lib", type=Path, required=True, help="Directory containing pytorch_fid 0.3.0")
    parser.add_argument("--fid-weights", type=Path, required=True, help="Released offline FID Inception weights")
    parser.add_argument("--clip-backend", choices=CLIP_BACKENDS, default=DEFAULT_CLIP_BACKEND)
    parser.add_argument("--clip-model-dir", type=Path, help="Local Transformers CLIP ViT-L/14 model and tokenizer")
    parser.add_argument("--feature-cache", type=Path, help="Reuse frozen feature objects across P1 output directories")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Generate the first eight frozen COCO1K samples")
    mode.add_argument("--run-full", action="store_true", help="Generate the authorized complete 1,000-sample panel")
    args = parser.parse_args(argv)
    try:
        print(run(args))
    except (OSError, ValueError, TypeError, KeyError, AssertionError, RuntimeError, ImportError,
            subprocess.CalledProcessError) as error:
        print(f"P1 run refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
