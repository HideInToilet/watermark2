"""Generate the four paired SD 2.1 Base releases using Gate C embedding paths."""

import hashlib
import importlib
import os
from pathlib import Path
import sys
import time
from tempfile import NamedTemporaryFile

import numpy as np

from ..stageC2_pgd_pc import file_sha256
from .build_manifest import DEFAULT_SELECTION_SEED, read_json, write_json
from .p1_metrics import load_rgb


ARMS = ("unwatermarked_sd21", "bare_gspp", "tripwire_appD_dinov2_128", "dct_tail_r24_2048_128")


def gate_c_module(name):
    # Gate C's deployed runner resolves its sibling through a top-level import.
    directory = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, directory)
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != Path(directory) / f"{name}.py":
        raise ValueError(f"Unexpected Gate C module resolution: {name}")
    return module


def paired_rows(rows):
    result = []
    for row in rows:
        raw = f"quality-panel-generation:{DEFAULT_SELECTION_SEED}:{row['sample_id']}".encode()
        seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
        result.append({**row, "seed": seed})
    if len({r["seed"] for r in result}) != len(rows):
        raise ValueError("Generation seed collision")
    return result


def reference_latents(core, key, row):
    rng = np.random.default_rng(row["seed"])
    noise = rng.standard_normal((4, 64, 64)).astype(np.float32)
    index = row["image_id"]
    written, noiseless, _ = key.encode_signs(index, rng)
    magnitudes = core.keyed_mag_streams(index, key.k_prng, d=16384)[0]
    return noise, written, noiseless, written * magnitudes


def measure(torch, action):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = action()
    torch.cuda.synchronize()
    return result, {"seconds": time.perf_counter() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


class Generator:
    def __init__(self, torch, core, c1, key, projection):
        self.torch, self.core, self.key, self.projection = torch, core, key, projection
        self.models = c1.ModelSuite(load_dinov2=True, load_lpips=False)
        self.channels = {arm: c1.make_channel_c1(arm) for arm in ARMS[2:]}
        self.finite = torch.ones((), dtype=torch.bool, device="cuda")
        self.models.pipe.vae.decoder.register_forward_hook(self.check_output)
        self.models.sb_hasher.hash_head.register_forward_hook(self.check_output)

    def check_output(self, _module, _inputs, output):
        # Check decoded pixels before uint8 conversion and hash logits before thresholding.
        self.finite.logical_and_(self.torch.isfinite(output).all())

    def generate(self, arm, row):
        noise, written, noiseless, spatial = reference_latents(self.core, self.key, row)
        dct = arm == ARMS[3]
        latent = self.core.dct_to_latent(spatial) if dct else spatial.reshape(4, 64, 64)
        self.finite.fill_(True)

        def decode(z):
            if z.shape != (4, 64, 64) or not np.isfinite(z).all():
                raise ValueError(f"Invalid noise latent for {arm}")
            image, = self.models.generate_native([row["prompt"]], z[None].astype(np.float32), bs=1)
            if image.mode != "RGB" or image.size != (512, 512):
                raise ValueError(f"Invalid SD 2.1 release format for {arm}")
            return image

        if arm == ARMS[0]:
            release = decode(noise)
        elif arm == ARMS[1]:
            release = decode(latent)
        else:
            draft = decode(latent)
            if dct:
                embedding = self.models.encode_sscd([draft])
                if not np.isfinite(embedding).all():
                    raise ValueError("Nonfinite SSCD draft embedding")
                bits = self.core.binarize_sscd(embedding, self.projection)[0]
            else:
                bits = self.models.encode_dinov2_128([draft], bs=1)[0]
            index = row["image_id"]
            embedded = self.channels[arm].embed(index, self.key.k_prng, written, noiseless, bits)
            release = decode(embedded["z_wm"])
        if not self.finite.item():
            raise ValueError(f"Nonfinite inference output for {arm}, {row['sample_id']}")
        return release


def release_checkpoint(root, arm, row, run_sha, produce):
    directory = root / arm
    image_path = directory / f"{row['image_id']:012d}.png"
    ledger = image_path.with_suffix(".json")
    identity = {"sample_id": row["sample_id"], "seed": row["seed"], "arm": arm, "run_sha256": run_sha}
    if ledger.exists():
        saved = read_json(ledger)
        if saved["identity"] != identity or saved["bytes"] != image_path.stat().st_size:
            raise ValueError(f"Release identity differs: {ledger}")
        image = load_rgb(image_path, saved["sha256"])
        if image.size != (512, 512):
            raise ValueError(f"Release size differs: {image_path}")
        return {"path": image_path, **saved}, True
    start = time.perf_counter()
    image = produce()
    directory.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            tmp = Path(stream.name)
            image.save(stream, format="PNG")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(image_path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    record = {"identity": identity, "sha256": file_sha256(image_path), "bytes": image_path.stat().st_size,
              "write_and_generation_seconds": time.perf_counter() - start}
    write_json(ledger, record)
    return {"path": image_path, **record}, False
