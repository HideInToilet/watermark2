"""Read-only validation for frozen offline SDXL assets and execution prerequisites."""

from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from ..gateC_confirm_20261203.stageC2_pgd_pc import file_sha256
from .cohorts import pinned_read
from .protocol import MODEL_ID, MODEL_REV, Q128_SHA, SEMANTIC_FORGERY, require, require_sha
from tools.repo_policy.policy import BASELINE_PINS, COMPUTE_POLICY, validate_env_offline_contract


UPSTREAM = Path(__file__).resolve().parents[2] / BASELINE_PINS["semantic-forgery"].submodule_path
ASSUMED_DISK_BYTES = 8 * 2**30
DEPENDENCIES = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "safetensors",
                "galois", "ldpc", "numpy", "scipy", "Pillow")
ASSETS = {"sdxl", "sscd", "dino", "masker", "sembind_source", "projections"}
TREE_ASSETS = {"sdxl", "dino"}
UPSTREAM_FILES = ("run_imprint_forgery.py", "run_reprompting.py", "utils/imprint_utils.py",
                  "utils/image_utils.py", "utils/utils.py")


def tree_files(root):
    require(root.is_dir(), f"Missing asset directory {root}")
    files = []
    for path in root.rglob("*"):
        require(not (path.is_symlink() and path.is_dir()), f"Linked asset directory {path}")
        if not path.is_dir():
            require(path.is_file(), f"Invalid asset file {path}")
            require("confirm128" not in path.resolve().parts, f"Excluded asset {path}")
            files.append(path.relative_to(root).as_posix())
    require(files, f"Empty asset directory {root}")
    return sorted(files)


def tree_sha256(root, files):
    rows = (f"{file_sha256(root / name)}  {name}\n" for name in files)
    return sha256("".join(rows).encode()).hexdigest()


def verify_published_source(upstream):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], stderr=subprocess.PIPE)

    require(upstream.is_dir(), f"Missing pinned checkout {upstream}")
    require(git("rev-parse", "HEAD").decode().strip() == SEMANTIC_FORGERY,
            f"Missing pinned semantic-forgery revision {SEMANTIC_FORGERY}")
    verify = {}
    for name in UPSTREAM_FILES:
        digest = sha256(git("show", f"{SEMANTIC_FORGERY}:{name}")).hexdigest()
        require(file_sha256(upstream / name) == digest, f"Changed published source: {name}")
        verify[name] = digest
    return verify


def check_assets(lock_path, lock_sha):
    lock = pinned_read(lock_path, lock_sha, "offline asset lock")
    require(lock["model"] == MODEL_ID and lock["revision"] == MODEL_REV and lock["variant"] in ("fp16", None),
            "Expected the pinned SDXL Base 1.0 snapshot and known weight variant")
    require(set(lock["assets"]) == ASSETS, "Incomplete model asset lock")
    paths = {role: Path(entry["path"]) for role, entry in lock["assets"].items()}
    sem = BASELINE_PINS["SemBind"].parameters
    require(lock["assets"]["masker"]["sha256"] == sem["masker_sha256"] and
            lock["assets"]["sembind_source"]["sha256"] == sem["model_source_sha256"],
            "SemBind masker and source must match their published pins")
    require(paths["sdxl"].name == MODEL_REV, "SDXL path must name the pinned snapshot")
    for role, path in paths.items():
        require(path.is_absolute() and "confirm128" not in path.resolve().parts, f"Invalid offline asset path: {role}")
        entry = lock["assets"][role]
        require_sha(entry["sha256"], role)
        if role in TREE_ASSETS:
            files = tree_files(path)
            require(files == entry["files"], f"{role} asset tree differs from its lock")
            if role == "sdxl":
                suffix = ".fp16.safetensors" if lock["variant"] else ".safetensors"
                needed = {"model_index.json", "scheduler/scheduler_config.json",
                          *(f"{idx}/config.json" for idx in ("unet", "vae", "text_encoder", "text_encoder_2")),
                          *(f"{idx}/tokenizer_config.json" for idx in ("tokenizer", "tokenizer_2")),
                          *(f"{idx}/diffusion_pytorch_model{suffix}" for idx in ("unet", "vae")),
                          *(f"{idx}/model{suffix}" for idx in ("text_encoder", "text_encoder_2"))}
            else:
                needed = {"config.json", "preprocessor_config.json", "model.safetensors"}
            require(needed <= set(files), f"Missing {role} asset files: {sorted(needed - set(files))}")
            actual = tree_sha256(path, files)
        else:
            require(path.is_file(), f"Missing {role} asset {path}")
            actual = file_sha256(path)
        require(actual == entry["sha256"], f"{role} asset SHA-256 mismatch")
    with np.load(paths["projections"], allow_pickle=False) as bundle:
        projection = np.ascontiguousarray(bundle["Q128"], dtype=np.float64)
    require(projection.shape == (512, 128) and sha256(projection.tobytes()).hexdigest() == Q128_SHA,
            "Q128 differs from the frozen public projection")
    installed = {name: version(name) for name in DEPENDENCIES}
    require(lock["versions"] == installed, "Installed offline dependencies differ from the asset lock")
    return paths, lock["variant"], projection, installed


def output_path(path, host):
    output = path.resolve()
    root = Path(host.workspace_root) / "gateE_sdxl_dct128"
    require(root.resolve() == root and output.is_relative_to(root) and output != root,
            f"Use a project-owned child directory under {root}")
    for current in (root, *[p for p in output.parents if p.is_relative_to(root)], output):
        require(not current.exists() or (current.is_dir() and current.stat().st_uid == os.getuid()),
                f"Output directory is not owned by this user: {current}")
    return output


def require_idle_gpu(host, slot):
    slots = sorted(i for i in host.authorized_gpu_uuids if host.host != "196" or i in (2, 3))
    require(slot in slots, f"Host {host.host} permits GPUs {slots} for Gate E, got {slot}")
    require(platform.system() == "Linux" and Path(host.workspace_root).is_dir(),
            f"GPU execution requires host {host.host}")
    uuid = host.authorized_gpu_uuids[slot]
    errors = validate_env_offline_contract(os.environ, host, {slot: uuid})
    require(not errors and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid,
            f"Offline UUID binding is required for slot {slot}: {errors}")

    def query(fields):
        return subprocess.check_output(["nvidia-smi", "-i", str(slot), fields,
                                        "--format=csv,noheader,nounits"], text=True).strip()

    identity = query("--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu")
    seen, name, total, used, utilization = (x.strip() for x in identity.split(","))
    require(seen == uuid and int(total) >= 24000 and int(used) <= 50
            and int(utilization) == 0 and not query("--query-compute-apps=pid"),
            f"Slot {slot} is busy, has the wrong UUID or is below the 24 GB profile: {identity}")
    require(shutil.disk_usage(host.workspace_root).free >= ASSUMED_DISK_BYTES, "Less than 8 GiB project disk space")
    return {"host": host.host, "slot": slot, "uuid": uuid, "name": name, "total_mib": int(total),
            "preflight_used_mib": int(used)}
