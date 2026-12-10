"""Read-only validation of the assets and physical resources on server 249."""

from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

import numpy as np

from experiments.gateC_confirm_20261203.stageC2_pgd_pc import file_sha256
from experiments.gateE_sdxl_dct128.assets import tree_files, tree_sha256, verify_published_source

from .protocol import (APPD, CAL_SHA, DCT, FROZEN_KEYS, MANIFEST_SHA, Q128_SHA,
                       SOURCE_PROTOCOL_SHA, cohorts, require, smoke_cases)

BASE = Path("/data0/liyanlei/watermark_research")
RUN_ROOT = BASE / "p0_closure_20261210"
PYTHON = BASE / "envs/semantic_forgery_py310/bin/python"
PRC = BASE / "envs/phase1_prc_extra"
GATE_C = BASE / "exp_tripwire_beat/gateC_20261203"
ARCHIVE = GATE_C / "stageC1_confirm100"
ROOT = Path(__file__).resolve().parents[2]
C1_FROZEN = ROOT / "experiments/gateC_confirm_20261203/stageC1_frozen"
D_FROZEN = ROOT / "experiments/gateD_dct128_20261208/frozen"
GPU = {
    "A": "GPU-e6f35928-0155-f121-e707-1eaf3c14965c",
    "B": "GPU-9644fb82-cb6f-7311-8017-eaee41409bb7",
}
BUDGET_BYTES = 4 * 2**30
SD21_REV = "0094d483a120f3f33dafbd187ea4aa60d10de75c"
SD15_REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SD21 = BASE / "cache/huggingface/hub/models--Manojb--stable-diffusion-2-1-base/snapshots" / SD21_REV
SD15 = BASE.parent / "huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots" / SD15_REV
DINO = BASE / "models/sembind/dinov2-giant"
SSCD = BASE / "models/sscd/sscd_disc_mixup.torchscript.pt"
MASKER = BASE / "models/sembind/sembind_masker.pth"
SEMBIND_SOURCE = BASE / "runs/sembind_chain_revalidation_20261111/official/model.py"
ALEXNET = BASE / "cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
UPSTREAM = BASE / "third_party/semantic-forgery"
COVERS = BASE / "datasets/coco_test2017_official/test2017"
MANIFEST = GATE_C / "protocol/gateC_manifest_v1.json"
SOURCE = BASE / "runs/unified_n200_v1/protocol.json"
PROJECTIONS = GATE_C / "protocol/public_ortho_projs_v1.npz"
TREE_PINS = {
    SD21: "b9bec36f8b708fc6c62fe6a177fb61611f0e382fae438a53d22b981f3e6a2faf",
    SD15: "ac75c44392d610b9f632112c730b274b771a01e93ca879f4675ffb4431f27d67",
    DINO: "4a571f8bf16d79e8ad63eb6970ac221c2a7a4f425cbafe7c127f19124d083986",
}
FILE_PINS = {
    MANIFEST: MANIFEST_SHA, SOURCE: SOURCE_PROTOCOL_SHA,
    PROJECTIONS: "d257765350854b3a1dd77ee3603be171060dedadd838d32193e1110721ca48d0",
    SSCD: "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56",
    MASKER: "85f98477bc5c3ae37d429b527d852384fefe70a4c69b25b483759635f3e9ebfd",
    SEMBIND_SOURCE: "ee22217258acd3c86899ce616cc5d7dbb6d14948208145a1daa7ace0c1943da3",
    ALEXNET: "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    C1_FROZEN / "cal50_frozen_thresholds.json": CAL_SHA,
    C1_FROZEN / "tripwire_appD_aux_fit.json": "07dbfb46cded09a798acda7707952897426dd828698edb174714d56a952df727",
    D_FROZEN / "pc_disjoint_cal100.json": "0d8ce70903a43859d45ade0dfe71e51047fe915ce49a5a63c8898a5772477919",
}
VERSIONS = {"torch": "2.5.1", "torchvision": "0.20.1", "diffusers": "0.31.0",
            "transformers": "4.46.3", "lpips": "0.1.4", "galois": "0.4.1", "ldpc": "0.1.51",
            "numpy": "1.26.0", "scipy": "1.13.1"}
CACHE_VARS = {
    "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub",
    "TRANSFORMERS_CACHE": "hf/hub", "XDG_CACHE_HOME": "xdg", "TORCH_HOME": "torch",
    "TORCH_EXTENSIONS_DIR": "torch_extensions", "TRITON_CACHE_DIR": "triton",
    "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib", "CUDA_CACHE_PATH": "cuda",
    "PIP_CACHE_DIR": "pip",
}


def require_host():
    require(socket.gethostname().split(".")[0] == "server249" and BASE.is_dir(),
            "Execution requires server249")


def environment(uuid=None):
    env = dict(os.environ)
    env.update({key: str(RUN_ROOT / "cache" / child) for key, child in CACHE_VARS.items()})
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PIP_NO_INDEX="1",
               PYTHONPATH=os.pathsep.join((str(PRC), str(ROOT))), CUDA_VISIBLE_DEVICES=uuid or "",
               WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
    return env


def gpu_receipt(*, idle):
    require_host()
    receipt = {}
    for track, uuid in GPU.items():
        def query(fields):
            return subprocess.check_output(["nvidia-smi", "--id=" + uuid, fields,
                                            "--format=csv,noheader,nounits"], text=True).strip()
        device, utilization, used, total = [v.strip() for v in
                                            query("--query-gpu=uuid,utilization.gpu,memory.used,memory.total").split(",")]
        apps = query("--query-compute-apps=pid")
        processes = [int(pid) for pid in apps.splitlines() if pid.strip()]
        require(device == uuid, f"Unexpected GPU UUID {device}")
        receipt[track] = {"uuid": uuid, "utilization": int(utilization), "memory_used_mib": int(used),
                          "total_mib": int(total), "compute_pids": processes}
    if idle:
        require(all(r["utilization"] == 0 and not r["compute_pids"] for r in receipt.values()),
                f"Both authorized GPUs must be idle: {receipt}")
    return receipt


def disk_receipt():
    free = shutil.disk_usage(BASE).free
    allocated = 0
    files_seen = set()
    if RUN_ROOT.exists():
        for directory, dirs, names in os.walk(RUN_ROOT, followlinks=False):
            for name in [".", *dirs, *names]:
                path = Path(directory) / name
                st = path.lstat()
                inode = (st.st_dev, st.st_ino)
                if inode not in files_seen:
                    files_seen.add(inode)
                    allocated += max(st.st_size, st.st_blocks * 512)
    require(free >= BUDGET_BYTES and allocated < BUDGET_BYTES,
            f"Storage gate failed: free {free}, run allocated {allocated}, limit {BUDGET_BYTES}")
    return {"filesystem_free_bytes": free, "run_allocated_bytes": allocated, "limit_bytes": BUDGET_BYTES}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned(path, expected):
    require(path.is_file(), f"Missing file {path}")
    actual = file_sha256(path)
    require(actual == expected, f"Digest mismatch for {path}: expected {expected}, got {actual}")
    return actual


def cover_path(source, case):
    row = source["cross_covers_200"][case.index]
    require(row["uid"] == case.uid, "Cover row identity mismatch")
    path = COVERS / Path(row["path"]).name
    pinned(path, row["file_sha256"])
    return path


def frozen_key_path(case, archive=ARCHIVE):
    return archive / "keys" / f"confirm_block_{case.block}.pkl"


def frozen_block(case, archive=ARCHIVE):
    return archive / "confirm100" / f"block_{case.block}"


def frozen_arm(case, arm, archive=ARCHIVE):
    return frozen_block(case, archive) / "arms" / arm


def release_path(case, arm, archive=ARCHIVE):
    base = frozen_arm(case, arm, archive)
    meta = read(base / "prep_meta.json")
    row = meta["rows"][case.pos]
    require((meta["block_id"], meta["arm"], row["pos"], row["source_uid"], row["dataset"]) ==
            (case.block, arm, case.pos, case.uid, case.dataset), "Frozen release identity mismatch")
    path = base / "images" / f"{case.pos:02d}.png"
    pinned(path, row["png_sha256"])
    return path


def imprint_path(case, arm, archive=ARCHIVE):
    base = frozen_arm(case, arm, archive) / "imprint_live/cross_imprint"
    row = read(base / f"{case.pos:02d}_loss.json")
    path = base / f"{case.pos:02d}_s150.png"
    pinned(path, row["sha256_s150"])
    return path


def check_assets(*, track, smoke=False, archive=ARCHIVE):
    require_host()
    report = {"pins": {}, "errors": []}
    pins, errors = report["pins"], report["errors"]

    def attempt(label, operation):
        try:
            result = operation()
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            errors.append(f"{label}: {exc}")
        else:
            pins[label] = result

    for path, expected in FILE_PINS.items():
        attempt(str(path), lambda: pinned(path, expected))
    for path, expected in TREE_PINS.items():
        def check_tree():
            children = tree_files(path)
            actual = tree_sha256(path, children)
            require(actual == expected, f"Expected {expected}; observed {actual}")
            return {"sha256": actual, "n_files": len(children), "directory": path.name}
        attempt(str(path), check_tree)

    def package_versions():
        found = {name: version(name) for name in VERSIONS}
        require(found == VERSIONS, f"Frozen package mismatch: {found}")
        return found

    attempt("packages", package_versions)
    attempt("lpips_linear", lambda: pinned(Path(distribution("lpips").locate_file("lpips/weights/v0.1/alex.pth")),
                                            "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"))
    attempt("semantic_forgery_source", lambda: verify_published_source(UPSTREAM))
    attempt("disk", disk_receipt)
    if errors:
        return report
    try:
        source = read(SOURCE)
        queue = cohorts(read(MANIFEST), source)
        with np.load(PROJECTIONS, allow_pickle=False) as values:
            q = np.ascontiguousarray(values["Q128"], dtype="<f8")
        from .carrier import array_sha
        require(q.shape == (512, 128) and array_sha(q) == Q128_SHA
                and np.allclose(q.T @ q, np.eye(128), atol=1e-12), "Frozen Q128 is invalid")
        pins["cohort_counts"] = {k: len(v) for k, v in queue.items()}
        pins["cohort_uids"] = {k: [c.uid for c in v] for k, v in queue.items()}
        pins["cohort_upstream_indices"] = {k: [c.upstream_index for c in v] for k, v in queue.items()}
        pins["public_q128"] = Q128_SHA
    except (OSError, ValueError, KeyError, IndexError) as exc:
        errors.append(f"frozen cohort: {exc}")
        return report

    cross = (*queue["a2"], *queue["b"]) if smoke else (queue["a2"] if track == "A" else queue["b"])
    if smoke:
        cross = smoke_cases(cross)
    for case in {c.id: c for c in cross}.values():
        attempt(f"cross_cover_{case.id}", lambda: str(cover_path(source, case)))

    if track == "A" or smoke:
        if not archive.is_dir():
            errors.append(f"Missing frozen Gate C confirmation archive {archive}")
            return report
        a1 = smoke_cases(queue["a1"]) if smoke else queue["a1"]
        a2 = smoke_cases(queue["a2"]) if smoke else queue["a2"]
        for case in {c.block: c for c in a1}.values():
            attempt(f"frozen_key_{case.block}", lambda: pinned(frozen_key_path(case, archive), FROZEN_KEYS[case.block]))
            prep = frozen_block(case, archive) / "block_prep.npz"
            attempt(f"block_prep_{case.block}", lambda: file_sha256(prep))
        for case in a1:
            attempt(f"frozen_release_{case.id}_{DCT}", lambda: file_sha256(release_path(case, DCT, archive)))
            features = frozen_arm(case, DCT, archive) / "rel_features.npz"
            if f"dct_features_{case.block}" not in pins:
                attempt(f"dct_features_{case.block}", lambda: file_sha256(features))
        for case in a2:
            attempt(f"frozen_release_{case.id}_{APPD}", lambda: file_sha256(release_path(case, APPD, archive)))
            for arm in (DCT, APPD):
                attempt(f"frozen_imprint_{case.id}_{arm}", lambda: file_sha256(imprint_path(case, arm, archive)))
    return report
