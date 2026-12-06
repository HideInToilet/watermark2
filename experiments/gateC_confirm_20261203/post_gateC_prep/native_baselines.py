"""Native Gaussian Shading and GS-S latent entry points for offline verification."""

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import importlib.util
from math import comb
from pathlib import Path
from secrets import token_bytes

import numpy as np
from scipy.stats import truncnorm

from scripts.defense.codeword_binding import keyed_order
from ..stageC2_pgd_pc import file_sha256


GS_SOURCE_REVISION = "09c678fadc7545acf7be12647ddf2a5e66f6a9dc"
SEMBIND_SOURCE_REVISION = "337c9f90a150157ac1d410208ae20e6530ca8cdd"
SEMBIND_SOURCE_SHA256 = "ee22217258acd3c86899ce616cc5d7dbb6d14948208145a1daa7ace0c1943da3"
# Released masker digest recorded in protocols/conditional_anchor_pilot_20261112.json.
SEMBIND_MASKER_SHA256 = "85f98477bc5c3ae37d429b527d852384fefe70a4c69b25b483759635f3e9ebfd"
LATENT_SHAPE = (4, 64, 64)
GS_BIT_SHAPE = (4, 8, 8)
GS_BITS = 256
GS_REPETITIONS = 64
GS_ACCEPT_MIN = 182
SEMBIND_BITS = 1024
SEMBIND_MASK_RATIO = 1.0
SEMBIND_IMAGE_PROTOCOL = {
    "model": "Stable Diffusion v2.1 Base",
    "resolution": 512,
    "generation": {"scheduler": "DPM-Solver", "steps": 50, "guidance": 7.5},
    "verification": {"inversion": "Hong et al. exact inversion", "steps": 50, "inverse_order": 0},
    "dino": "DINOv2-Giant CLS feature, L2-normalized",
    "mask_ratio": SEMBIND_MASK_RATIO,
    "decision": "Native GS majority BA > 181/256 after query-conditioned unbinding",
}


@dataclass(frozen=True)
class GSKey:
    stream_key: bytes = field(repr=False)
    nonce: bytes = field(repr=False)

    def __post_init__(self):
        if type(self.stream_key) is not bytes or len(self.stream_key) != 32:
            raise ValueError("Gaussian Shading requires a 32-byte ChaCha20 key")
        if type(self.nonce) is not bytes or len(self.nonce) != 12:
            raise ValueError("Gaussian Shading requires a 12-byte ChaCha20 nonce")

    @classmethod
    def fresh(cls):
        """Generate per-image stream material from the OS CSPRNG."""
        return cls(token_bytes(32), token_bytes(12))


def _bits(values, count):
    data = np.asarray(values)
    if data.size != count or data.dtype.kind not in "biuf" or not np.isin(data, (0, 1)).all():
        raise ValueError(f"Expected {count} binary bits")
    return data.astype(np.uint8, copy=False).reshape(-1)


def _latent(values):
    data = np.asarray(values)
    if data.shape not in (LATENT_SHAPE, (1, *LATENT_SHAPE)) or data.dtype.kind not in "fi":
        raise ValueError("Expected numeric 4x64x64 latent with optional singleton batch")
    if not np.isfinite(data).all():
        raise ValueError("Expected a finite latent")
    return data


def chacha20_xor(data: bytes, key: GSKey) -> bytes:
    """Match the published 96-bit nonce, counter-zero stream for an SD 2.1 latent."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

    if len(data) > int(np.prod(LATENT_SHAPE)) // 8:
        raise ValueError("Gaussian Shading stream exceeds the SD 2.1 latent size")
    # The backend receives four state words. Within these 32 blocks, its 64-bit
    # counter cannot carry into nonce word 0, so the IETF state evolves identically.
    stream = Cipher(algorithms.ChaCha20(key.stream_key, b"\x00" * 4 + key.nonce), mode=None).encryptor()
    return stream.update(data) + stream.finalize()


def _stream_bits(bits, key):
    packed = np.packbits(bits, bitorder="big").tobytes()
    return np.unpackbits(np.frombuffer(chacha20_xor(packed, key), dtype=np.uint8), bitorder="big")


def gs_encode(owner_bits, key: GSKey, rng: np.random.Generator) -> np.ndarray:
    """Tile, encrypt and draw from the corresponding Gaussian half-buckets."""
    tiled = np.tile(_bits(owner_bits, GS_BITS).reshape(GS_BIT_SHAPE), (1, 8, 8))
    encrypted = _stream_bits(tiled.reshape(-1), key)
    lo = np.where(encrypted == 1, 0.0, -np.inf)
    hi = np.where(encrypted == 1, np.inf, 0.0)
    return truncnorm.rvs(lo, hi, random_state=rng).reshape(1, *LATENT_SHAPE).astype(np.float16)


def gs_decode(inverted_latent, key: GSKey) -> np.ndarray:
    recovered_signs = (_latent(inverted_latent).reshape(-1) > 0).astype(np.uint8)
    tiles = _stream_bits(recovered_signs, key).reshape(4, 8, 8, 8, 8)
    # Split the repeated spatial tiles on the two outer spatial axes.
    return (tiles.sum(axis=(1, 3)) > GS_REPETITIONS // 2).astype(np.uint8)


def gs_verdict(decoded_bits, owner_bits) -> dict:
    matches = int(np.count_nonzero(_bits(decoded_bits, GS_BITS) == _bits(owner_bits, GS_BITS)))
    return {"matches": matches, "bits": GS_BITS, "ba": matches / GS_BITS, "accepted": matches >= GS_ACCEPT_MIN}


def gs_verify(inverted_latent, owner_bits, key: GSKey) -> dict:
    return gs_verdict(gs_decode(inverted_latent, key), owner_bits)


def gs_ideal_false_positive_rate() -> Fraction:
    """Exact single-key Binomial(256, 0.5) upper tail at the strict BA rule.

    Majority votes on fair input copies have a tie bias toward zero. The
    binomial model averages over independently uniform owner-message bits.
    """
    return Fraction(sum(comb(GS_BITS, k) for k in range(GS_ACCEPT_MIN, GS_BITS + 1)), 2**GS_BITS)


def load_sembind_masker(model_source: Path, checkpoint: Path):
    """Load the released 1,024-bit head on CPU from explicitly supplied local files."""
    source = model_source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SEMBIND_SOURCE_SHA256:
        raise ValueError("SemBind model source SHA-256 differs from the pinned release")
    if file_sha256(checkpoint) != SEMBIND_MASKER_SHA256:
        raise ValueError("SemBind masker SHA-256 differs from the pinned release")
    import torch

    spec = importlib.util.spec_from_file_location("gatec_official_sembind", model_source)
    if spec is None:
        raise ValueError("Expected a pinned Python model module")
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(model_source), "exec"), module.__dict__)
    masker = module.AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=SEMBIND_BITS)
    masker.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return masker.eval().requires_grad_(False)


def sembind_codes(cls_embeddings, masker) -> np.ndarray:
    """Use the released binarize stage, including its zero-logit tie convention."""
    import torch
    from torch.nn.functional import normalize

    x = torch.as_tensor(cls_embeddings, dtype=torch.float32)
    if (x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 1536 or not torch.isfinite(x).all()
            or (x.norm(dim=1) <= 1e-12).any()):
        raise ValueError("Expected nonzero, finite DINOv2-Giant CLS embeddings shaped N by 1536")
    if masker.training:
        raise ValueError("The released SemBind masker must be in eval mode")
    with torch.no_grad():
        codes = masker(normalize(x, dim=1), stage="binarize", s=12.0)
    if tuple(codes.shape) != (len(x), SEMBIND_BITS):
        raise ValueError("Expected the full 1,024-bit SemBind head")
    return _bits(codes.detach().cpu().numpy(), len(x) * SEMBIND_BITS).reshape(len(x), SEMBIND_BITS)


def sembind_permutation(key: bytes) -> np.ndarray:
    """Use the repository's keyed-order realization of the published secret permutation."""
    return keyed_order(key, b"sembind/permutation/", int(np.prod(LATENT_SHAPE)))


def sembind_gs_sign_mask(code, permutation) -> np.ndarray:
    """Tile the full semantic code with sigma=1 for standalone GS-S."""
    n = int(np.prod(LATENT_SHAPE))
    order = np.asarray(permutation)
    if order.shape != (n,) or order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Expected a complete permutation of the 16,384 coordinates")
    tiled = np.tile(_bits(code, SEMBIND_BITS), n // SEMBIND_BITS)
    return (1 - 2 * tiled[order].astype(np.int8)).reshape(LATENT_SHAPE)


def gs_sembind_embed(owner_bits, key: GSKey, auxiliary_code, permutation, rng: np.random.Generator) -> np.ndarray:
    return gs_encode(owner_bits, key, rng) * sembind_gs_sign_mask(auxiliary_code, permutation)


def gs_sembind_verify(inverted_latent, owner_bits, key: GSKey, query_code, permutation) -> dict:
    unbound = _latent(inverted_latent) * sembind_gs_sign_mask(query_code, permutation)
    return gs_verify(unbound, owner_bits, key)


def channel_hash_control() -> dict:
    """Return a proposed matched 128-bit design for a fresh development/calibration run."""
    channels = {
        "adjswap": {"kind": "adjswap", "M": 1024, "gap_lo_q": 0.70, "gap_hi_q": 1.00},
        "full_reflection": {"kind": "tripwire_full", "M": 16384},
    }
    return {
        "status": "proposed_for_fresh_development",
        "common": {
            "payload_bits": 128, "sign_carrier": "spatial GS++",
            "owner_model": "Stable Diffusion 2.1 Base",
            "generation_steps": 50, "generation_guidance": 7.5,
            "verifier": {"ddim_inversion_steps": 50, "vae_latent_optimization_steps": 100},
            "ecc": {"type": "polar_crc", "crc_bits": 24, "list_size": 8},
            "semantic_scorer": "hard 128-bit agreement",
            "hash_factor_includes_scorer": False,
            "reference_policy": "Reference veto disabled for all four mechanistic control cells",
            "decode_failure": "Sign miss is Unwatermarked. ECC failure after a sign hit is Unverified.",
            "pairing": "Identical prompts, source, cover, block key and verifier budget within each block.",
            "calibration": "Freeze an absolute unconditional clean-acceptance operating point on disjoint data.",
        },
        "arms": [
            {"channel": channel, "channel_config": {**options, "msg_bits": 128, "list_size": 8}, "hash": hasher}
            for channel, options in channels.items()
            for hasher in ("sscd_ortho_128", "dinov2_sembind_first128")
        ],
    }
