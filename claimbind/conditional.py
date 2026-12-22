"""Blind soft decisions conditioned on both signed magnitude levels of each symbol."""

from __future__ import annotations

import itertools

import numpy as np
from claimbind.carrier import crc16_ccitt_32, gauss_to_halfnorm, latent_to_dct


def predictive_scores(center, offset, received, cells):
    """Estimate affine gain and noise by cell, holding out all repeats of the bit being scored."""
    m, d, y = map(lambda x: np.asarray(x, dtype=np.float64), (center, offset, received))
    c = np.asarray(cells)
    if m.ndim != 2 or m.shape != d.shape or m.shape != y.shape or m.shape != c.shape:
        raise ValueError("Inputs must be matching bit by repeat matrices")
    if not all(np.isfinite(v).all() for v in (m, d, y)):
        raise ValueError("Nonfinite input")
    if c.dtype.kind not in "iu" or c.size == 0 or c.min() < 0 or c.max() >= 64:
        raise ValueError("Invalid cell indices")
    nb, nr = m.shape
    nc = int(c.max()) + 1
    address = (np.arange(nb)[:, None] * nc + c.astype(np.int64)).ravel()

    def others(v):
        terms = np.bincount(address, weights=v.ravel(), minlength=nb * nc).reshape(nb, nc)
        return terms.sum(0, keepdims=True) - terms

    n = others(np.ones_like(m))
    safe = np.maximum(n, 1.0)
    mx, my = others(m) / safe, others(y) / safe
    xx = others(m * m) / safe - mx * mx
    xy = others(m * y) / safe - mx * my
    yy = others(y * y) / safe - my * my
    good = (n >= 3) & (xx > 1e-12) & (yy > 1e-12) & (xy > 0)
    gain = np.where(good, xy / np.maximum(xx, 1e-12), 0.0)
    # The residual includes the unobserved symbols. This avoids a subtraction of guessed signal power.
    var = np.maximum(yy - gain * xy, 1e-12)

    def expand(arr):
        return arr.ravel()[address].reshape(nb, nr)

    residual = (y - expand(my)) - expand(gain) * (m - expand(mx))
    scores = np.sum(d * expand(gain / var) * residual, axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid score")
    return scores


def levels(reader, nonce):
    """Compute conditional means without the original seed, prompt, image or message."""
    draft = reader.prepare_draft_latent(seed=0, nonce_u16=nonce)
    idx = reader.slot_idx
    _, xi = reader._derive_pilot_xi(nonce)
    gamma = reader.gamma_vec[idx]
    base = np.sqrt(1.0 - gamma**2) * draft["g0"][idx]
    plus = gauss_to_halfnorm(base + gamma * xi)
    minus = gauss_to_halfnorm(base - gamma * xi)
    return (plus + minus) * 0.5, (plus - minus) * 0.5, draft["sigma"][idx]


def symbols(reader, latent, nonce, pooled=False):
    idx = reader.slot_idx
    center, offset, sign = levels(reader, nonce)
    y = latent_to_dct(np.asarray(latent, dtype=np.float64))[idx] * sign
    bands = np.full(idx.shape, -1, dtype=np.int64)
    for j, mask in enumerate(reader.slot_band_masks):
        bands[mask[idx]] = j
    if bands.min() < 0:
        raise ValueError("Uncovered symbol")
    cells = bands if pooled else 4 * bands + idx // 4096
    return predictive_scores(center, offset, y, cells)


def checked_word(llrs, config):
    """Use the hybrid reader's fixed hard decision, candidate order, cost and CRC criterion."""
    v = np.asarray(llrs, dtype=np.float64)
    if v.shape != (48,) or not np.isfinite(v).all():
        raise ValueError("Expected 48 finite scores")
    hard = (v >= 0).astype(np.uint8)
    if np.array_equal(crc16_ccitt_32(hard[:32]), hard[32:]):
        return hard, 0
    order = np.argsort(np.abs(v))[: config.list_flip_candidates].tolist()
    for size in range(1, config.max_list_flips + 1):
        best = None
        for pos in itertools.combinations(order, size):
            candidate = hard.copy()
            candidate[list(pos)] ^= 1
            if np.array_equal(crc16_ccitt_32(candidate[:32]), candidate[32:]):
                cost = sum(abs(float(v[k])) for k in pos)
                if best is None or cost < best[0]:
                    best = (cost, candidate)
        if best is not None:
            return best[1], size
    return hard, -1


class ConditionalReader:
    """Keep the original detection, header, global score and hard decoder settings."""

    def __init__(self, carrier, *, pooled=False):
        self.carrier = carrier
        self.pooled = pooled

    def decode_and_score_blind(self, z_hat_4x64x64, query_global_unit_vec=None):
        result = self.carrier.decode_and_score_blind(z_hat_4x64x64, query_global_unit_vec)
        if not result["detected"]:
            return result
        llrs = symbols(self.carrier, z_hat_4x64x64, result["nonce_hat"], self.pooled)
        word, flips = checked_word(llrs, self.carrier.cfg)
        return {**result, "crc_ok": flips >= 0, "flips_used": flips, "l32_bits": word[:32]}
