"""SDXL sign layout and Gate C magnitude-code port."""

from functools import lru_cache
import math

import numpy as np
from scipy.fft import dctn, idctn

from ..gateC_confirm_20261203 import gateC_core as core
from ..gateC_confirm_20261203.post_gateC_prep.sdxl_layout_check import dct_shell_mask
from .protocol import APPD, BARE, DCT, DCT_TAIL_FRAC, RAW_MATCH_MIN, SDXL_LAYOUT, SELECTION, require


SHAPE = SDXL_LAYOUT.shape
DIM = SDXL_LAYOUT.dimensions
SHELL = dct_shell_mask(SDXL_LAYOUT).ravel()
TAIL = core.tail_flip_threshold_for_fraction(DCT_TAIL_FRAC)


class SDXLBlindGSPP(core.BlindGSPP):
    HALF = SDXL_LAYOUT.gspp_half
    GS_REPS = SDXL_LAYOUT.gspp_owner_repetitions
    GS_RAW_THRESH = RAW_MATCH_MIN


def make_key(name, entropy):
    require(len(entropy) == 32 and core.HAS_PRC_DEPS, "SDXL requires a 32-byte seed and local galois/ldpc")
    return SDXLBlindGSPP.keygen_fresh(f"{SELECTION}/{name}", entropy)


@lru_cache(maxsize=2)
def codec(arm):
    require(arm in (APPD, DCT), "Unsupported semantic carrier")
    return core.FastSCLPolarCodec(N=SDXL_LAYOUT.dct_slots if arm == DCT else DIM, msg_bits=128)


def latent(values):
    array = np.asarray(values, dtype=np.float64)
    require(array.shape == SHAPE and np.isfinite(array).all(), "Expected a finite (4,128,128) latent")
    return array


def coefficients(values, arm):
    z = latent(values)
    return (dctn(z, type=2, axes=(1, 2), norm="ortho") if arm == DCT else z).ravel()


def spatial(values, arm):
    z = latent(values.reshape(SHAPE))
    return (idctn(z, type=2, axes=(1, 2), norm="ortho") if arm == DCT else z).astype(np.float32)


def slot_parameters(arm, index, prng):
    magnitude, pad, permutation, _ = core.keyed_mag_streams(index, prng, d=DIM)
    flipped = core.quantile_flip(magnitude)
    if arm == APPD:
        positions = np.arange(DIM)
    else:
        require(arm == DCT, "Unsupported semantic carrier")
        shell = permutation[SHELL[permutation]]
        gap = np.abs(magnitude[shell] - flipped[shell])
        positions = shell[gap >= TAIL][:SDXL_LAYOUT.dct_slots]
        require(len(positions) == SDXL_LAYOUT.dct_slots, "Insufficient DCT-Tail eligible slots")
    return positions, magnitude, flipped[positions], pad[positions]


def draft(arm, signs, key, index):
    magnitude, _, _, _ = core.keyed_mag_streams(index, key.k_prng, d=DIM)
    return spatial(signs * magnitude, arm)


def embed(arm, signs, key, index, payload):
    bits = np.asarray(payload)
    require(bits.shape == (128,) and np.isin(bits, (0, 1)).all(), "Expected exactly 128 binary semantic bits")
    positions, magnitude, flipped, pad = slot_parameters(arm, index, key.k_prng)
    encoded = codec(arm).encode(bits) ^ pad
    magnitude[positions] = np.where(encoded == 1, flipped, magnitude[positions])
    return spatial(signs * magnitude, arm)


def recover(arm, values, index, signs, prng):
    positions, magnitude, flipped, pad = slot_parameters(arm, index, prng)
    original = magnitude[positions].copy()
    average = (original + flipped) / 2
    magnitude[positions] = average
    observed = values * signs
    gain = float(np.clip(np.dot(observed, magnitude) / (np.dot(magnitude, magnitude) + 1e-12), .3, 3.))
    residual = observed - gain * magnitude
    variance = max(float(np.mean(residual**2) - np.sum((gain * (original - average))**2) / DIM), 1e-4)
    x = observed[positions]
    llr = ((x - gain * flipped)**2 - (x - gain * original)**2) / (2 * variance)
    decoded, _ = codec(arm).decode(np.where(pad == 0, llr, -llr))
    return decoded


def candidate(arm, z, key):
    values = coefficients(z, arm)
    detected = key.decode_blind(values)
    matches, index = detected["gs_raw_match"], detected["index_hat"]
    result = {"raw_matches": matches, "index_hat": index, "score": None, "drift": None}
    if not detected["detected"] or arm == BARE:
        return result, None
    return result, recover(arm, values, index, detected["sigma_hat"], key.k_prng)


def score_semantic(arm, payload, feature, projection, weights):
    if payload is None:
        return None
    if arm == APPD:
        _, score, valid = core.score_tripwire_weighted_llr(payload, feature, weights)
    else:
        _, score, valid = core.score_sscd_sym_and_asym(payload, feature, projection)
    require(valid and math.isfinite(score), "Nonfinite or invalid semantic score")
    return score
