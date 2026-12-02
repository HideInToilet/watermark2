"""
Exact CRC-24C Polar Code (Fast-SCL List Decoder) + Measure-Preserving Magnitude Channels
for Instance-Preserving Forgery-Evident Watermarking.

Supports:
  - 'full'        : Tripwire-WM full quantile reflection Flip(a) = F^{-1}(1 - F(a)) on all d coords
  - 'stratified'  : K-stratum measure-preserving quantile reflection Flip_K(a) on all d coords
  - 'sparse'      : Keyed random subset S of size m = rho * d (power of 2) with full Flip on S, untouched outside S
All three are provably measure-preserving (exact i.i.d. half-normal |z| -> exact N(0, I_d) z).
"""
import math
import time
import hashlib
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# CRC-24C (5G NR TS 38.212, poly 0x1B2B117, init all ones)
# ---------------------------------------------------------------------------
CRC24C_POLY = 0x1B2B117


def crc24c_bits(msg_bits: np.ndarray) -> np.ndarray:
    """Compute 24-bit CRC24C of a 1D uint8/bool bit array."""
    reg = 0xFFFFFF
    for b in msg_bits.astype(np.uint8):
        top = (reg >> 23) & 1
        reg = ((reg << 1) & 0xFFFFFF) | int(b)
        if top:
            reg ^= (CRC24C_POLY & 0xFFFFFF)
    # Flush 24 zero bits
    for _ in range(24):
        top = (reg >> 23) & 1
        reg = (reg << 1) & 0xFFFFFF
        if top:
            reg ^= (CRC24C_POLY & 0xFFFFFF)
    return np.array([(reg >> (23 - i)) & 1 for i in range(24)], dtype=np.uint8)


def crc24c_check(bits_with_crc: np.ndarray) -> bool:
    h_len = len(bits_with_crc) - 24
    expected = crc24c_bits(bits_with_crc[:h_len])
    return bool(np.array_equal(expected, bits_with_crc[h_len:]))


# ---------------------------------------------------------------------------
# Polar Code Construction (Gaussian Approximation of Density Evolution)
# ---------------------------------------------------------------------------
def _phi(x: float) -> float:
    if x < 10.0:
        return math.exp(-0.4527 * (x ** 0.86) + 0.0218)
    return math.sqrt(math.pi / x) * math.exp(-x / 4.0) * (1.0 - 10.0 / (7.0 * x))


def _phi_inv(y: float) -> float:
    if y >= 1.0 - 1e-15:
        return 0.0
    if y <= 1e-300:
        return 1000.0
    # Binary search on monotonic decreasing _phi(x)
    lo, hi = 0.0, 200.0
    while _phi(hi) > y and hi < 1e6:
        hi *= 2.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _phi(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def polar_info_set_ga(N: int, K: int, design_llr: float = 0.5) -> np.ndarray:
    """Return boolean mask of length N with exactly K True entries in exact recursive tree leaf order."""
    assert N > 0 and (N & (N - 1)) == 0, "N must be a power of 2"
    n = int(round(math.log2(N)))
    # At root -> left child is minus (check node), right child is plus (variable node).
    # Expanding each node into [minus, plus] matches the recursive tree leaf order [0..N-1] exactly!
    means = [float(design_llr)]
    for _ in range(n):
        nxt = []
        for m in means:
            p = _phi(m)
            p_minus = 1.0 - (1.0 - p) * (1.0 - p)
            nxt.append(_phi_inv(p_minus))
            nxt.append(2.0 * m)
        means = nxt
    means_arr = np.array(means, dtype=np.float64)
    top_idx = np.argsort(means_arr)[-K:]
    is_info = np.zeros(N, dtype=bool)
    is_info[top_idx] = True
    return is_info


def polar_encode_recursive(u: np.ndarray) -> np.ndarray:
    """Arikan recursive polar transform matching our tree: [enc(u_L) ^ enc(u_R), enc(u_R)]."""
    N = len(u)
    x = u.astype(np.uint8).copy()
    step = 1
    while step < N:
        x_view = x.reshape(-1, 2, step)
        x_view[:, 0, :] ^= x_view[:, 1, :]
        step *= 2
    return x


class FastSCLPolarCodec:
    """Exact log-domain Fast-SCL Polar decoder (Rate-0 and Rep pruned) with CRC-24C."""

    def __init__(self, N: int, msg_bits: int, crc_bits: int = 24, design_llr: float = 0.5, list_size: int = 8):
        self.N = N
        self.msg_bits = msg_bits
        self.crc_bits = crc_bits
        self.K = msg_bits + crc_bits
        self.list_size = list_size
        self.is_info = polar_info_set_ga(N, self.K, design_llr=design_llr)
        self.info_idx = np.flatnonzero(self.is_info)
        # Precompute node types for fast pruning
        self._node_info = {}
        self._precompute_tree(0, N)

    def _precompute_tree(self, lo: int, hi: int):
        sub = self.is_info[lo:hi]
        cnt = int(sub.sum())
        if cnt == 0:
            self._node_info[(lo, hi)] = 'R0'
        elif hi - lo > 1 and cnt == 1 and bool(sub[-1]):
            self._node_info[(lo, hi)] = 'REP'
        elif hi - lo == 1:
            self._node_info[(lo, hi)] = 'LEAF_INFO'
        else:
            self._node_info[(lo, hi)] = 'SPLIT'
            mid = (lo + hi) // 2
            self._precompute_tree(lo, mid)
            self._precompute_tree(mid, hi)

    def encode(self, h_bits: np.ndarray) -> np.ndarray:
        h = np.asarray(h_bits, dtype=np.uint8).ravel()
        assert len(h) == self.msg_bits
        if self.crc_bits == 24:
            payload = np.concatenate([h, crc24c_bits(h)])
        else:
            payload = h
        u = np.zeros(self.N, dtype=np.uint8)
        u[self.info_idx] = payload
        return polar_encode_recursive(u)

    @staticmethod
    def _boxplus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Exact log-domain check-node update:
        # sign(a)*sign(b)*min(|a|,|b|) + log(1 + exp(-|a+b|)) - log(1 + exp(-|a-b|))
        abs_a = np.abs(a)
        abs_b = np.abs(b)
        min_ab = np.minimum(abs_a, abs_b)
        sgn = np.where((a >= 0) == (b >= 0), 1.0, -1.0)
        corr = np.log1p(np.exp(-np.minimum(np.abs(a + b), 30.0))) - np.log1p(np.exp(-np.minimum(np.abs(a - b), 30.0)))
        return sgn * min_ab + corr

    def decode(self, llr: np.ndarray, list_size: int = None):
        """
        Decode LLR array of length N (positive -> bit 0 more likely).
        Returns (decoded_msg_bits, best_pm) or (None, None) if no path passes CRC.
        """
        L_max = self.list_size if list_size is None else list_size
        llr_in = np.asarray(llr, dtype=np.float64).reshape(1, self.N)
        pm = np.zeros(1, dtype=np.float64)
        # Store recovered info bits only for active paths: shape (cur_L, num_decoded_info)
        info_hist = np.zeros((1, self.K), dtype=np.uint8)
        info_pos = [0]

        def recurse(cur_llr: np.ndarray, cur_pm: np.ndarray, cur_hist: np.ndarray, lo: int, hi: int):
            ntype = self._node_info[(lo, hi)]
            m = hi - lo
            cur_L = cur_llr.shape[0]

            if ntype == 'R0':
                # All bits are 0
                pen = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                return np.zeros((cur_L, m), dtype=np.uint8), cur_pm + pen, cur_hist

            if ntype == 'REP' or ntype == 'LEAF_INFO':
                # Single info bit b governs all m outputs equally
                pen0 = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                pen1 = np.sum(np.logaddexp(0.0, cur_llr), axis=1)
                pm0 = cur_pm + pen0
                pm1 = cur_pm + pen1
                all_pm = np.concatenate([pm0, pm1])
                all_parent = np.concatenate([np.arange(cur_L), np.arange(cur_L)])
                all_bit = np.concatenate([np.zeros(cur_L, dtype=np.uint8), np.ones(cur_L, dtype=np.uint8)])
                if len(all_pm) > L_max:
                    keep = np.argpartition(all_pm, L_max)[:L_max]
                    keep = keep[np.argsort(all_pm[keep])]
                else:
                    keep = np.argsort(all_pm)
                new_pm = all_pm[keep]
                parents = all_parent[keep]
                bits = all_bit[keep]
                new_hist = cur_hist[parents].copy()
                new_hist[:, info_pos[0]] = bits
                info_pos[0] += 1
                s = np.broadcast_to(bits[:, None], (len(keep), m)).copy()
                return s, new_pm, new_hist

            # SPLIT
            mid = (lo + hi) // 2
            half = m // 2
            a = cur_llr[:, :half]
            b = cur_llr[:, half:]
            llr_left = self._boxplus(a, b)
            s_left, pm_after_l, hist_after_l = recurse(llr_left, cur_pm, cur_hist, lo, mid)

            # Need parent mapping? WAIT! In recursive SCL, a & b belong to the paths BEFORE left recursion!
            # We MUST track parent permutation across left recursion!
            raise RuntimeError("Use iterative/indexed path tracking")

        # Clean path-tracked recursion (passes full active_llr stack or parent indices!)
        def recurse_tracked(cur_llr: np.ndarray, cur_pm: np.ndarray, cur_hist: np.ndarray, lo: int, hi: int):
            """
            Returns (partial_sum, new_pm, new_hist, ancestor_idx)
            where ancestor_idx[k] is the index in input cur_llr that path k descended from.
            """
            ntype = self._node_info[(lo, hi)]
            m = hi - lo
            cur_L = cur_llr.shape[0]

            if ntype == 'R0':
                pen = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                return (
                    np.zeros((cur_L, m), dtype=np.uint8),
                    cur_pm + pen,
                    cur_hist,
                    np.arange(cur_L, dtype=np.int32),
                )

            if ntype == 'REP' or ntype == 'LEAF_INFO':
                pen0 = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                pen1 = np.sum(np.logaddexp(0.0, cur_llr), axis=1)
                all_pm = np.concatenate([cur_pm + pen0, cur_pm + pen1])
                all_parent = np.concatenate([np.arange(cur_L, dtype=np.int32), np.arange(cur_L, dtype=np.int32)])
                all_bit = np.concatenate([np.zeros(cur_L, dtype=np.uint8), np.ones(cur_L, dtype=np.uint8)])
                if len(all_pm) > L_max:
                    keep = np.argpartition(all_pm, L_max)[:L_max]
                    keep = keep[np.argsort(all_pm[keep])]
                else:
                    keep = np.argsort(all_pm)
                parents = all_parent[keep]
                bits = all_bit[keep]
                new_hist = cur_hist[parents].copy()
                new_hist[:, info_pos[0]] = bits
                info_pos[0] += 1
                s = np.broadcast_to(bits[:, None], (len(keep), m)).copy()
                return s, all_pm[keep], new_hist, parents

            mid = (lo + hi) // 2
            half = m // 2
            a = cur_llr[:, :half]
            b = cur_llr[:, half:]
            llr_left = self._boxplus(a, b)
            s_left, pm_l, hist_l, anc_l = recurse_tracked(llr_left, cur_pm, cur_hist, lo, mid)

            # Reindex a, b to match surviving paths after left subtree
            a_l = a[anc_l]
            b_l = b[anc_l]
            llr_right = b_l + np.where(s_left == 0, a_l, -a_l)
            s_right, pm_r, hist_r, anc_r = recurse_tracked(llr_right, pm_l, hist_l, mid, hi)

            s_left_r = s_left[anc_r]
            s_comb = np.concatenate([s_left_r ^ s_right, s_right], axis=1)
            anc_comb = anc_l[anc_r]
            return s_comb, pm_r, hist_r, anc_comb

        _, final_pm, final_hist, _ = recurse_tracked(llr_in, pm, info_hist, 0, self.N)
        order = np.argsort(final_pm)
        for idx in order:
            cand = final_hist[idx]
            if self.crc_bits == 24:
                if crc24c_check(cand):
                    return cand[:self.msg_bits].copy(), float(final_pm[idx])
            else:
                return cand[:self.msg_bits].copy(), float(final_pm[idx])
        return None, None


# ---------------------------------------------------------------------------
# Measure-Preserving Magnitude Reflection Channels
# ---------------------------------------------------------------------------
def halfnorm_cdf(a: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * norm.cdf(a) - 1.0, 1e-12, 1.0 - 1e-12)


def halfnorm_ppf(u: np.ndarray) -> np.ndarray:
    u_c = np.clip(u, 1e-12, 1.0 - 1e-12)
    return norm.ppf(0.5 * (1.0 + u_c))


def quantile_flip(a: np.ndarray, K: int = 1) -> np.ndarray:
    """
    Measure-preserving K-stratum quantile reflection on half-normal magnitudes.
    K=1 is Tripwire-WM's full Flip(a) = F^{-1}(1 - F(a)).
    K>=2 partitions [0, 1] into K equal-mass strata and reflects within each stratum.
    Exact involution: quantile_flip(quantile_flip(a, K), K) == a.
    """
    u = halfnorm_cdf(a)
    if K == 1:
        u_flip = 1.0 - u
    else:
        k_idx = np.minimum(np.floor(u * K).astype(np.int64), K - 1)
        u_flip = (2.0 * k_idx + 1.0) / float(K) - u
    return halfnorm_ppf(u_flip)


def keyed_prng_streams(index_i: int, key_bytes: bytes, d: int = 16384):
    """Expand (index_i, key_bytes) via SHAKE-256 into ref half-normal magnitudes, OTP pi, and keyed coord perm."""
    seed_in = key_bytes + int(index_i).to_bytes(8, 'big')
    # Reference uniform -> half-normal
    u_raw = hashlib.shake_256(seed_in + b'|mag').digest(d * 8)
    u = (np.frombuffer(u_raw, dtype=np.uint64).astype(np.float64) + 0.5) / (2.0 ** 64)
    mag_ref = halfnorm_ppf(u)
    # OTP pi in {0, 1}^d
    pi_raw = hashlib.shake_256(seed_in + b'|otp').digest(d)
    pi = (np.frombuffer(pi_raw, dtype=np.uint8) & 1).astype(np.uint8)
    # Keyed random permutation of coordinates (used by sparse channel)
    perm_seed = int.from_bytes(hashlib.shake_256(seed_in + b'|perm').digest(8), 'big')
    rng = np.random.default_rng(perm_seed)
    perm = rng.permutation(d)
    return mag_ref, pi, perm


def embed_magnitude_channel(mag_ref: np.ndarray, pi: np.ndarray, perm: np.ndarray,
                            codeword: np.ndarray, mode: str = 'stratified', K: int = 3):
    """
    Embed codeword of length M <= d into mag_ref.
    mode='full'       : K=1, M=d
    mode='stratified' : K>=2, M=d
    mode='sparse'     : K=1, M<d embedded on perm[:M], rest untouched!
    Returns (mag_out, active_idx, g_active, gflip_active).
    """
    d = len(mag_ref)
    M = len(codeword)
    mag_out = mag_ref.copy()
    if mode in ('full', 'stratified'):
        assert M == d
        active = np.arange(d)
        k_use = 1 if mode == 'full' else K
    elif mode == 'sparse':
        assert M <= d
        active = perm[:M]
        k_use = K
    else:
        raise ValueError(mode)
    b = (codeword.astype(np.uint8) ^ pi[active])
    g = mag_ref[active]
    g_flip = quantile_flip(g, K=k_use)
    mag_out[active] = np.where(b == 0, g, g_flip)
    return mag_out, active, g, g_flip


def extract_magnitude_llrs(z_hat: np.ndarray, sigma_hat: np.ndarray,
                           mag_ref: np.ndarray, pi: np.ndarray, perm: np.ndarray,
                           M: int, mode: str = 'stratified', K: int = 3):
    """
    Tripwire-WM Appendix B.2 affine Gaussian channel fit & soft demapping + reference-field T statistic.
    Returns (llrs_active, alpha_hat, nu_hat, T_stat).
    """
    d = len(mag_ref)
    if mode in ('full', 'stratified'):
        active = np.arange(d)
        k_use = 1 if mode == 'full' else K
    elif mode == 'sparse':
        active = perm[:M]
        k_use = K
    else:
        raise ValueError(mode)

    # Compute a_bar across ALL d coords (untouched coords have exact expected mag = mag_ref!)
    a_bar = mag_ref.copy()
    spread_sq = np.zeros(d, dtype=np.float64)
    g = mag_ref[active]
    g_flip = quantile_flip(g, K=k_use)
    a_bar[active] = 0.5 * (g + g_flip)
    spread_sq[active] = (0.5 * (g - g_flip)) ** 2

    u = sigma_hat.astype(np.float64) * z_hat.astype(np.float64)
    alpha_hat = float(np.sum(u * a_bar) / (np.sum(a_bar ** 2) + 1e-12))
    alpha_hat = float(np.clip(alpha_hat, 0.3, 3.0))
    resid = np.mean((u - alpha_hat * a_bar) ** 2) - np.mean((alpha_hat ** 2) * spread_sq)
    nu2_hat = max(float(resid), 1e-4)

    # Reference-field z-score T = sqrt(d) * corr(u, a_bar)
    u_c = u - np.mean(u)
    ab_c = a_bar - np.mean(a_bar)
    corr = float(np.sum(u_c * ab_c) / (np.sqrt(np.sum(u_c ** 2) * np.sum(ab_c ** 2)) + 1e-12))
    T_stat = math.sqrt(d) * corr

    # Soft LLR on active coordinates (positive -> codeword bit 0)
    u_act = u[active]
    # Note: u_act = sigma_hat * z_hat; (z_hat - alpha*sigma_hat*g)^2 == (u_act - alpha*g)^2 when sigma_hat in {-1,+1}
    d_flip = (u_act - alpha_hat * g_flip) ** 2
    d_orig = (u_act - alpha_hat * g) ** 2
    raw_llr = (d_flip - d_orig) / (2.0 * nu2_hat)
    pad_sign = np.where(pi[active] == 0, 1.0, -1.0)
    llrs = pad_sign * raw_llr
    return llrs, alpha_hat, math.sqrt(nu2_hat), T_stat


if __name__ == '__main__':
    print("=== Unit Test: Fast-SCL CRC-24C Polar Codec + Measure-Preserving Channels ===")
    rng = np.random.default_rng(20261202)
    configs = [
        ("Tripwire-Full (d=16384, 128b)", 16384, 128, 'full', 1),
        ("Tripwire-Full (d=16384, 64b)",  16384,  64, 'full', 1),
        ("Stratified-K2 (d=16384, 64b)",  16384,  64, 'stratified', 2),
        ("Stratified-K3 (d=16384, 64b)",  16384,  64, 'stratified', 3),
        ("Stratified-K4 (d=16384, 64b)",  16384,  64, 'stratified', 4),
        ("Sparse-25%    (m=4096,  64b)",   4096,  64, 'sparse', 1),
        ("Sparse-12.5%  (m=2048,  64b)",   2048,  64, 'sparse', 1),
    ]
    key = b'test_master_key_32bytes_12345678'
    for name, M, hlen, mode, K in configs:
        codec = FastSCLPolarCodec(N=M, msg_bits=hlen, crc_bits=24, design_llr=0.5, list_size=8)
        # Test at SNR = alpha/nu in [0.40, 0.50, 0.70, 1.00] (20 trials each)
        res_str = []
        t_dec_tot = 0.0
        n_dec = 0
        for snr in [0.40, 0.50, 0.70, 1.00]:
            ok = 0
            wrong = 0
            T_vals = []
            for trial in range(10):
                mag_ref, pi, perm = keyed_prng_streams(trial, key, d=16384)
                sigma = rng.choice([-1.0, 1.0], size=16384)
                h = rng.integers(0, 2, size=hlen, dtype=np.uint8)
                cw = codec.encode(h)
                mag, _, _, _ = embed_magnitude_channel(mag_ref, pi, perm, cw, mode=mode, K=K)
                z_true = sigma * mag
                alpha = 0.85
                nu = alpha / snr
                z_hat = alpha * z_true + rng.normal(0.0, nu, size=16384)
                llrs, a_h, nu_h, T_s = extract_magnitude_llrs(z_hat, sigma, mag_ref, pi, perm, M=M, mode=mode, K=K)
                t0 = time.perf_counter()
                h_dec, _ = codec.decode(llrs)
                t_dec_tot += time.perf_counter() - t0
                n_dec += 1
                T_vals.append(T_s)
                if h_dec is not None:
                    if np.array_equal(h_dec, h):
                        ok += 1
                    else:
                        wrong += 1
            res_str.append(f"SNR={snr:.2f}: {ok:2d}/10(w={wrong},T={np.mean(T_vals):.1f})")
        print(f"{name:32s} | dec={1000*t_dec_tot/n_dec:5.1f}ms | " + " | ".join(res_str))
