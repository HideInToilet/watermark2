"""SDXL sign layout and Gate C magnitude-code port."""

from functools import lru_cache
import math

import numpy as np
from scipy.fft import dctn, idctn

from ..gateC_confirm_20261203 import gateC_core as core
from ..gateC_confirm_20261203.post_gateC_prep.sdxl_layout_check import dct_shell_mask
from .protocol import APPD, BARE, DCT, DCT_TAIL_FRAC, RAW_MATCH_MIN, SDXL_LAYOUT, SELECTION, reference_veto, require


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
    return decode_payload(values, signs, *slot_parameters(arm, index, prng), arm=arm)


def decode_payload(values, signs, positions, magnitude, flipped, pad, *, arm):
    original = magnitude[positions].copy()
    average = (original + flipped) / 2
    reference = magnitude.copy()
    reference[positions] = average
    observed = values * signs
    gain = float(np.clip(np.dot(observed, reference) / (np.dot(reference, reference) + 1e-12), .3, 3.))
    residual = observed - gain * reference
    variance = max(float(np.mean(residual**2) - np.sum((gain * (original - average))**2) / DIM), 1e-4)
    x = observed[positions]
    llr = ((x - gain * flipped)**2 - (x - gain * original)**2) / (2 * variance)
    decoded, _ = codec(arm).decode(np.where(pad == 0, llr, -llr))
    return decoded


def reference_statistics(arm, values, signs, index, prng, positions, magnitude, flipped):
    _, _, permutation, _ = core.keyed_mag_streams(index, prng, d=DIM)
    untouched = np.ones(DIM, dtype=bool)
    untouched[positions] = False
    midpoint = magnitude.copy()
    midpoint[positions] = (magnitude[positions] + flipped) / 2

    def z1(mask):
        return core.compute_2d_ref_stats(values, signs, magnitude, np.flatnonzero(mask),
                                         permutation, midpoint)["Z1_all"]

    return {"Z1_all": z1(untouched), "Z1_shell": z1(untouched & SHELL) if arm == DCT else None}


def scrub_magnitude(arm, z, seed, *, shell_only):
    # Shell restriction always refers to spatial DCT frequency, including for the spatial arms.
    domain = DCT if shell_only else arm
    values = coefficients(z, domain).copy()
    fresh = np.copysign(np.abs(np.random.default_rng(seed).standard_normal(DIM)), values)
    if shell_only:
        values[SHELL] = fresh[SHELL]
    else:
        values = fresh
    return spatial(values, domain)


def candidate(arm, z, key, *, decode=True):
    values = coefficients(z, arm)
    detected = key.decode_blind(values)
    matches, index = detected["gs_raw_match"], detected["index_hat"]
    result = {"raw_matches": matches, "index_hat": index, "score": None, "drift": None,
              "Z1_all": None, "Z1_shell": None}
    if not detected["detected"] or arm == BARE:
        return result, None
    positions, magnitude, flipped, pad = slot_parameters(arm, index, key.k_prng)
    signs = detected["sigma_hat"]
    result.update(reference_statistics(arm, values, signs, index, key.k_prng, positions, magnitude, flipped))
    payload = None
    if decode and not reference_veto(arm, result):
        payload = decode_payload(values, signs, positions, magnitude, flipped, pad, arm=arm)
    return result, payload


def score_semantic(arm, payload, feature, projection, weights):
    if payload is None:
        return None
    if arm == APPD:
        _, score, valid = core.score_tripwire_weighted_llr(payload, feature, weights)
    else:
        _, score, valid = core.score_sscd_sym_and_asym(payload, feature, projection)
    if not valid or not math.isfinite(score):
        raise FloatingPointError("Nonfinite or invalid semantic score")
    return score
