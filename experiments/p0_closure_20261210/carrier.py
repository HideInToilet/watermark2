"""Adapters around frozen Gate C channel, sign decoder and score helpers."""

from copy import copy
import hashlib
import hmac
import math

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core

from .protocol import APPD, DCT, FULL, PROTOCOL, SHELL_DINO, SHELL_SSCD, SPATIAL, require

RADII = core.dct_radial_grid()
SHELL = RADII >= 24.


def channel(arm, *, r_min=24, slots=2048):
    kind, radius = {
        SPATIAL: ("tail_sparse", 0), FULL: ("dct_tail", 0),
        SHELL_SSCD: ("dct_tail", r_min), SHELL_DINO: ("dct_tail", 24),
        DCT: ("dct_tail", 24), APPD: ("tripwire_full", 0),
    }[arm]
    return core.MagnitudeChannel(kind, 16384 if arm == APPD else slots, 128,
                                 tail_frac=PROTOCOL["tail_frac"], r_min=radius)


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def projection(secret):
    """HMAC-SHA256 domain separation with PCG64 Gaussian matrix and positive QR diagonal."""
    require(len(secret) >= 32, "Projection key must contain at least 32 bytes")
    tag = hmac.digest(secret, b"sscd-q128", "sha256")
    matrix = np.random.default_rng(int.from_bytes(tag, "big")).standard_normal((512, 128))
    q, r = np.linalg.qr(matrix, mode="reduced")
    signs = np.where(np.diag(r) < 0., -1., 1.)
    return np.ascontiguousarray(q * signs, dtype="<f8")


def draft_latent(key, pos, signs, *, dct):
    mags = core.keyed_mag_streams(pos, key.k_prng)[0]
    coefs = signs * mags
    return (core.dct_to_latent(coefs) if dct else coefs.reshape(4, 64, 64)).astype(np.float32)


def matched_energy(spatial, full):
    require(not spatial["fallback"] and not full["fallback"]
            and spatial["slot_sig"] == full["slot_sig"]
            and spatial["energy_l2_sq"] == full["energy_l2_sq"]
            and spatial["n_swapped"] == full["n_swapped"],
            "Spatial versus full-DCT matched slots or energy differ")


def scrub(z, seed, shell_only):
    w = core.latent_to_dct(z)
    mask = SHELL if shell_only else np.ones(len(w), dtype=bool)
    w[mask] = np.where(w[mask] < 0, -1., 1.) * np.abs(np.random.default_rng(seed).normal(size=mask.sum()))
    return core.dct_to_latent(w).astype(np.float32), mask


def attenuate(z, factor):
    require(0 <= factor <= 1, "Invalid high-shell attenuation")
    w = core.latent_to_dct(z)
    w[SHELL] *= factor
    return core.dct_to_latent(w).astype(np.float32)


def reference(w, signs, mag, perm, ab, mask, *, absent="too_few_reference_coordinates"):
    count = int(mask.sum())
    if count < 512:
        return {"z": None, "n_ref": count, "n_stat": 0, "reason": absent}
    idx = np.flatnonzero(mask)
    result = core.compute_2d_ref_stats(w, signs, mag, idx, perm, ab)
    return {"z": float(result["Z1_all"]), "n_ref": count, "n_stat": result["n_ref_stat"], "reason": None}


def observe(z, key, ch, *, arm, feature, q, weights, resampled=None, decoded=None):
    z = np.asarray(z, dtype=np.float64)
    require(z.shape == (4, 64, 64) and np.isfinite(z).all(), "Invalid verifier latent")
    w = core.latent_to_dct(z) if ch.is_dct else z.ravel()
    g = decoded if decoded is not None else key.decode_blind(w)
    row = {"sign": bool(g["detected"]), "ecc": False, "index_hat": g["index_hat"],
           "gs_raw_match": g["gs_raw_match"], "gs_maj_match": g["gs_maj_match"],
           "score": None, "T_orig": None, "fallback": False}
    absent = {"z": None, "n_ref": None, "n_stat": 0, "reason": "sign_not_detected"}
    row.update(Z1_all=absent, Z1_shell=absent)
    if not g["detected"]:
        return row
    ih, signs = g["index_hat"], g["sigma_hat"]
    mag, _, perm, pair_seed = core.keyed_mag_streams(ih, key.k_prng)
    sel = ch._select_slots(signs, mag, perm, pair_seed)
    untouched = np.ones(len(w), dtype=bool)
    if not sel["fallback"]:
        untouched[sel["active"]] = False
    c = ch.extract_and_decode(z, ih, signs, key.k_prng)
    row["fallback"] = bool(c["fallback"])
    row["ecc"] = c["h_dec"] is not None
    if row["ecc"]:
        scorer = core.score_tripwire_weighted_llr if arm in (APPD, SHELL_DINO) else core.score_sscd_sym_and_asym
        _, score, valid = scorer(c["h_dec"], feature, weights if arm in (APPD, SHELL_DINO) else q)
        if valid:
            require(math.isfinite(score), "Nonfinite semantic score")
            row["score"] = float(score)
    row["T_orig"] = c["T_orig"]
    row["Z1_all"] = reference(w, signs, mag, perm, mag, untouched, absent="no_untouched_payload_coordinates")
    if ch.is_dct:
        row["Z1_shell"] = reference(w, signs, mag, perm, mag, untouched & SHELL)
    else:
        row["Z1_shell"] = {"z": None, "n_ref": None, "n_stat": 0, "reason": "spatial_reference_has_no_dct_slots"}
    if resampled is not None:
        require(ch.is_dct and resampled.shape == untouched.shape, "Scrub mask must be in DCT coordinates")
        preserved = untouched & ~resampled
        row.update(preserved_Z1_all=reference(w, signs, mag, perm, mag, preserved,
                                             absent="no_preserved_reference_after_resampling"),
                   preserved_Z1_shell=reference(w, signs, mag, perm, mag, preserved & SHELL,
                                               absent="no_preserved_reference_after_resampling"))
    return row


def decoder_comparison(z, key, ch, expected_pos, expected_payload):
    """Match Gate C's erf channel probabilities with a decoder-only radial rescaling."""
    w = core.latent_to_dct(z)
    baseline = copy(key)
    baseline.max_bp_iter = PROTOCOL["a3_baseline"][1]
    improved = copy(key)
    improved.max_bp_iter = PROTOCOL["a3_new_bp_iterations"]
    rad = RADII[:key.HALF]
    groups = np.digitize(rad, PROTOCOL["a3_bands"][1:])
    scaled = w.copy()
    variance = []
    base = PROTOCOL["a3_baseline"][0]
    for band in range(len(PROTOCOL["a3_bands"])):
        mask = groups == band
        band_values = w[:key.HALF][mask]
        # Unit spread, zero mean prior with additive noise. Fit from this blind query.
        v = float(np.clip(np.mean(band_values ** 2) - 1.,
                          PROTOCOL["a3_variance_floor"], PROTOCOL["a3_variance_ceiling"]))
        scaled[np.flatnonzero(mask)] *= math.sqrt(base * (1. + base) / (v * (1. + v)))
        variance.append(v)

    def decode(decoder, x):
        g = decoder.decode_blind(x, default_var=base)
        result = {"sign": bool(g["detected"]), "index_recovered": g["index_hat"] == expected_pos,
                  "gs_raw_match": g["gs_raw_match"], "gs_maj_match": g["gs_maj_match"],
                  "ecc": False, "payload_recovered": False}
        if g["detected"]:
            c = ch.extract_and_decode(z, g["index_hat"], g["sigma_hat"], decoder.k_prng)
            result["ecc"] = c["h_dec"] is not None
            result["payload_recovered"] = result["index_recovered"] and np.array_equal(c["h_dec"], expected_payload)
        return result

    return {"constant8": decode(baseline, w), "radial20": decode(improved, scaled),
            "band_variance": variance, "latent_sha256": array_sha(z)}
