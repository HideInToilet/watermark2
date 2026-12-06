"""Synthetic SDXL layout checks for the scaled Gate C magnitude channels."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import dctn, idctn
from scipy.stats import binom

from ..gateC_core import quantile_flip, tail_flip_threshold_for_fraction


SD21_SHAPE = (4, 64, 64)
SDXL_SHAPE = (4, 128, 128)
# Gate C uses the tabulated 0.70 half-normal magnitude-gap quantile.
ADJSWAP_GAP_MIN = 0.8861
DCT_TAIL_FRAC = 0.35


@dataclass(frozen=True)
class Layout:
    shape: tuple[int, int, int]
    adjswap_pairs: int
    dct_slots: int
    dct_radius_min: int

    @property
    def dimensions(self):
        return math.prod(self.shape)

    @property
    def gspp_half(self):
        return self.dimensions // 2

    @property
    def gspp_owner_repetitions(self):
        return self.gspp_half // 256

    @property
    def normalized_dct_cutoff(self):
        # Orthonormal type-II modes have frequency k/(2N) cycles per latent sample.
        return self.dct_radius_min / (2 * self.shape[-1])


SD21_LAYOUT = Layout(SD21_SHAPE, adjswap_pairs=1024, dct_slots=2048, dct_radius_min=24)
SDXL_LAYOUT = Layout(SDXL_SHAPE, adjswap_pairs=4096, dct_slots=8192, dct_radius_min=48)


def ideal_raw_match_tail(matches: int, length: int) -> float:
    """Single-key ideal tail conditional on independent, uniform sign bits."""
    if type(matches) is not int or type(length) is not int or not 0 < matches <= length:
        raise ValueError("Expected positive integer match threshold within the sign half")
    return float(binom.sf(matches - 1, length, 0.5))


def sdxl_gspp_layout() -> dict:
    raw_min = 16815
    return {
        "shape": SDXL_LAYOUT.shape,
        "dimensions": SDXL_LAYOUT.dimensions,
        "prc_half": SDXL_LAYOUT.gspp_half,
        "gs_half": SDXL_LAYOUT.gspp_half,
        "owner_bits": 256,
        "owner_repetitions": SDXL_LAYOUT.gspp_owner_repetitions,
        "proposed_raw_match_min": raw_min,
        "ideal_iid_single_key_tail": ideal_raw_match_tail(raw_min, SDXL_LAYOUT.gspp_half),
        "status": "geometry_only",
        "requirements": "Port the PRC and GS++ index layout. Freeze fresh SDXL keys and SDXL-only calibration. "
                        "Measure the empirical false-positive rate on disjoint SDXL RGB nulls.",
    }


def _as_latent(values, layout: Layout) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    if data.shape != layout.shape or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite latent with shape {layout.shape}")
    return data


def _tile2x2(values):
    channels, height, width = values.shape
    return values.reshape(channels, height // 2, 2, width // 2, 2).transpose(0, 1, 3, 2, 4)


def haar_ll(values, layout: Layout = SDXL_LAYOUT) -> np.ndarray:
    return 0.5 * _tile2x2(_as_latent(values, layout)).sum(axis=(3, 4))


def adjacent_pairs(noiseless_signs, layout: Layout = SDXL_LAYOUT) -> np.ndarray:
    """Disjoint equal-sign neighbors in the original horizontal-first 2x2 tile order."""
    signs = _as_latent(noiseless_signs, layout)
    if not np.isin(signs, (-1, 1)).all():
        raise ValueError("Noiseless sign tensor must contain only -1 and +1")
    tiles = _tile2x2(signs).reshape(-1, 4)
    indices = _tile2x2(np.arange(layout.dimensions).reshape(layout.shape)).reshape(-1, 4)
    s00, s01, s10, s11 = tiles.T
    top, bottom = s00 == s01, s10 == s11
    both_unused = ~(top | bottom)
    present = np.column_stack((top, bottom, both_unused & (s00 == s10), both_unused & (s01 == s11)))
    candidate_indices = indices[:, [[0, 1], [2, 3], [0, 2], [1, 3]]]
    return candidate_indices[present]


def _padded_bits(values, count):
    bits = np.asarray(values)
    if bits.shape != (count,) or not np.isin(bits, (0, 1)).all():
        raise ValueError(f"Expected exactly {count} padded binary slot bits")
    return bits.astype(bool)


@dataclass(frozen=True)
class LayoutEdit:
    latent: np.ndarray
    slots: np.ndarray
    n_changed: int
    energy_l2_sq: float
    haar_ll_leak_l2_sq: float


def _edit(reference, out, slots, n_changed, layout):
    delta = out - reference
    ll = haar_ll(delta, layout)
    return LayoutEdit(out, slots, int(n_changed), float(np.sum(delta**2)), float(np.sum(ll**2)))


def apply_adjswap(
    latent, padded_bits, pair_seed: int, *, layout: Layout = SDXL_LAYOUT, noiseless_signs=None,
) -> LayoutEdit:
    """Select by absolute gap, permute candidates and swap magnitudes on one bits.

    For fixed signs and candidate order, each selected swap is an involution.
    Eligibility depends on unordered magnitudes, so the entire selected list
    stays fixed under any swap. On independent half-normal magnitudes the maps
    preserve the joint magnitude law conditional on the signs. Mixing them via
    independent padded bits preserves that law and hence the Gaussian marginals
    when the original signs are also independent and fair.
    """
    reference = _as_latent(latent, layout)
    bits = _padded_bits(padded_bits, layout.adjswap_pairs)
    written_signs = np.where(reference < 0, -1, 1)
    candidates = adjacent_pairs(written_signs if noiseless_signs is None else noiseless_signs, layout)
    order = np.random.default_rng(pair_seed).permutation(len(candidates))
    pairs = candidates[order]
    magnitudes = np.abs(reference).ravel()
    gaps = np.abs(magnitudes[pairs[:, 0]] - magnitudes[pairs[:, 1]])
    slots = pairs[gaps >= ADJSWAP_GAP_MIN][:layout.adjswap_pairs]
    if len(slots) != layout.adjswap_pairs:
        raise ValueError(f"Insufficient eligible AdjSwap pairs for {layout.shape}")
    moved = slots[bits]
    out = magnitudes.copy()
    out[moved.ravel()] = magnitudes[moved[:, ::-1].ravel()]
    return _edit(reference, written_signs * out.reshape(layout.shape), slots, len(moved), layout)


def dct_shell_mask(layout: Layout = SDXL_LAYOUT) -> np.ndarray:
    _, height, width = layout.shape
    radius_sq = np.arange(height)[:, None] ** 2 + np.arange(width)[None, :] ** 2
    return np.broadcast_to(radius_sq >= layout.dct_radius_min**2, layout.shape)


def apply_dct_shell(latent, padded_bits, slot_seed: int, *, layout: Layout = SDXL_LAYOUT) -> LayoutEdit:
    """Use the Gate C tail-gap rule and reflection within the scaled DCT shell."""
    reference = _as_latent(latent, layout)
    bits = _padded_bits(padded_bits, layout.dct_slots)
    coefficients = dctn(reference, axes=(1, 2), type=2, norm="ortho").ravel()
    magnitude = np.abs(coefficients)
    reflected = quantile_flip(magnitude)
    order = np.random.default_rng(slot_seed).permutation(layout.dimensions)
    shell = order[dct_shell_mask(layout).ravel()[order]]
    gap = np.abs(magnitude[shell] - reflected[shell])
    slots = shell[gap >= tail_flip_threshold_for_fraction(DCT_TAIL_FRAC)][:layout.dct_slots]
    if len(slots) != layout.dct_slots:
        raise ValueError(f"Insufficient eligible DCT-Shell slots for {layout.shape}")
    moved = slots[bits]
    if not len(moved):
        return _edit(reference, reference.copy(), slots, 0, layout)
    out = coefficients.copy()
    out[moved] = np.copysign(reflected[moved], coefficients[moved])
    spatial = idctn(out.reshape(layout.shape), axes=(1, 2), type=2, norm="ortho")
    return _edit(reference, spatial, slots, len(moved), layout)
