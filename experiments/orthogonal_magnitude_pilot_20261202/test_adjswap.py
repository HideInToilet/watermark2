"""Quick information-theoretic & Polar-decoding test of Codex's genius idea:
Same-Sign Adjacent-Coordinate Magnitude Swap (Zero-DC, 100% Exact N(0, I_d) Undetectable!).
"""
import math, time
import numpy as np
from scipy.stats import norm
from polar_mag_channel import FastSCLPolarCodec, keyed_prng_streams

def find_same_sign_adj_pairs(sigma_1d):
    """
    Reshape sigma to (4, 64, 64). Pair horizontal neighbors (2c, 2c+1) first, then vertical pairs
    among remaining unpaired coords? Simplest & cleanest: tile (4, 64, 64) into 8,192 disjoint
    horizontal 1x2 pairs (4, 64, 32, 2). Keep pairs where sigma[:, :, :, 0] == sigma[:, :, :, 1].
    Expected count: ~4,096 disjoint same-sign adjacent pairs!
    We can ALSO include disjoint 2x1 vertical pairs on unused 2x2 blocks to get ~6,144 pairs!
    """
    s = sigma_1d.reshape(4, 64, 64)
    idx_grid = np.arange(16384, dtype=np.int64).reshape(4, 64, 64)
    pairs = []
    # Partition each (4, 32, 32) 2x2 block: check horizontal (0,0)-(0,1) & (1,0)-(1,1);
    # if neither horizontal pair matches, check vertical (0,0)-(1,0) & (0,1)-(1,1)!
    for c in range(4):
        for r in range(0, 64, 2):
            for col in range(0, 64, 2):
                s00, s01 = s[c, r, col], s[c, r, col + 1]
                s10, s11 = s[c, r + 1, col], s[c, r + 1, col + 1]
                i00, i01 = idx_grid[c, r, col], idx_grid[c, r, col + 1]
                i10, i11 = idx_grid[c, r + 1, col], idx_grid[c, r + 1, col + 1]
                used = set()
                if s00 == s01:
                    pairs.append((i00, i01)); used.update([0, 1])
                if s10 == s11:
                    pairs.append((i10, i11)); used.update([2, 3])
                if 0 not in used and 2 not in used and s00 == s10:
                    pairs.append((i00, i10)); used.update([0, 2])
                if 1 not in used and 3 not in used and s01 == s11:
                    pairs.append((i01, i11)); used.update([1, 3])
    return np.array(pairs, dtype=np.int64)  # (P, 2)

rng = np.random.default_rng(20261202)
key = b'test_master_key_32bytes_12345678'
sigma = rng.choice([-1.0, 1.0], size=16384)
pairs = find_same_sign_adj_pairs(sigma)
print(f"Total disjoint same-sign adjacent pairs in 2x2 tiles: {len(pairs)} (covers {2*len(pairs)}/16384 coords)")

# Test Gap-Filtered Same-Sign Adjacent Swap for M in [4096, 2048, 1024] with 64b & 128b CRC-24C Polar!
# Note: Selecting pairs with |a - b| >= gap_thresh is 100% INVARIANT to swapping (a, b) <-> (b, a)!
# Hence conditioned on gap >= gap_thresh, swapping w.p. 1/2 (OTP) keeps (a, b) 100% EXACT i.i.d. half-normal!
for name, M, hlen, gap_q in [
    ("AdjSwap-All  (M=4096, 128b)", 4096, 128, 0.00),
    ("AdjSwap-All  (M=4096,  64b)", 4096,  64, 0.00),
    ("AdjSwap-Gap  (M=2048, 128b)", 2048, 128, 0.50),
    ("AdjSwap-Gap  (M=2048,  64b)", 2048,  64, 0.50),
    ("AdjSwap-Gap  (M=1024,  64b)", 1024,  64, 0.74),
]:
    codec = FastSCLPolarCodec(N=M, msg_bits=hlen, crc_bits=24, design_llr=0.5, list_size=8)
    # Fixed public gap threshold for exact measure preservation (no sample-dependent order stats!)
    # Compute theoretical quantile of |A - B| for A, B ~ i.i.d. |N(0,1)|
    sim_a = np.abs(rng.normal(size=200000))
    sim_b = np.abs(rng.normal(size=200000))
    gap_th = float(np.quantile(np.abs(sim_a - sim_b), max(0.0, gap_q - 0.04))) if gap_q > 0 else 0.0

    res = []
    cos_list = []
    for snr in [0.40, 0.50, 0.70, 1.00, 1.50]:
        ok = 0; wrong = 0
        for trial in range(10):
            mag_ref, pi, perm = keyed_prng_streams(trial, key, d=16384)
            s_t = rng.choice([-1.0, 1.0], size=16384)
            p_all = find_same_sign_adj_pairs(s_t)
            a_vals = mag_ref[p_all[:, 0]]
            b_vals = mag_ref[p_all[:, 1]]
            gaps = np.abs(a_vals - b_vals)
            # Keyed shuffle of pairs, take first M with gap >= gap_th
            p_rng = np.random.default_rng(10000 + trial)
            order = p_rng.permutation(len(p_all))
            elig = order[gaps[order] >= gap_th]
            assert len(elig) >= M, f"only {len(elig)} < {M} eligible pairs (gap_th={gap_th:.3f})"
            sel = p_all[elig[:M]]  # (M, 2)

            h = rng.integers(0, 2, size=hlen, dtype=np.uint8)
            cw = codec.encode(h)
            bits = cw ^ pi[:M]
            mag = mag_ref.copy()
            swap_mask = (bits == 1)
            j_idx = sel[:, 0]; k_idx = sel[:, 1]
            a0 = mag_ref[j_idx]; b0 = mag_ref[k_idx]
            mag[j_idx] = np.where(swap_mask, b0, a0)
            mag[k_idx] = np.where(swap_mask, a0, b0)

            z_ref = s_t * mag_ref
            z_true = s_t * mag
            # Verify exact local sum invariance!
            assert np.allclose(z_ref[j_idx] + z_ref[k_idx], z_true[j_idx] + z_true[k_idx])
            if snr == 0.40:
                cos_list.append(float(np.dot(z_ref, z_true) / (np.linalg.norm(z_ref) * np.linalg.norm(z_true))))

            alpha = 0.85
            nu = alpha / snr
            z_hat = alpha * z_true + rng.normal(0.0, nu, size=16384)

            # Exact soft LLR for pair swap:
            # H0 (bits=0): u_j ~ N(alpha*a0, nu^2), u_k ~ N(alpha*b0, nu^2)
            # H1 (bits=1): u_j ~ N(alpha*b0, nu^2), u_k ~ N(alpha*a0, nu^2)
            # LLR(bits=0 vs 1) = [ (u_j - a*b0)^2 + (u_k - a*a0)^2 - (u_j - a*a0)^2 - (u_k - a*b0)^2 ] / (2*nu^2)
            #                  = alpha * (u_j - u_k) * (a0 - b0) / nu^2  !! (Notice DC noise cancels out too!!)
            u = s_t * z_hat
            # Fit alpha, nu blindly using pair means (a0+b0)/2!
            a_bar = mag_ref.copy()
            spread_sq = np.zeros(16384)
            m_pair = 0.5 * (a0 + b0)
            d_pair = 0.5 * (a0 - b0)
            a_bar[j_idx] = m_pair; a_bar[k_idx] = m_pair
            spread_sq[j_idx] = d_pair ** 2; spread_sq[k_idx] = d_pair ** 2
            alpha_h = float(np.clip(np.sum(u * a_bar) / (np.sum(a_bar ** 2) + 1e-12), 0.3, 3.0))
            nu2_h = max(float(np.mean((u - alpha_h * a_bar) ** 2) - np.mean((alpha_h ** 2) * spread_sq)), 1e-4)

            raw_llr = alpha_h * (u[j_idx] - u[k_idx]) * (a0 - b0) / nu2_h
            llrs = np.where(pi[:M] == 0, 1.0, -1.0) * raw_llr
            hd, _ = codec.decode(llrs)
            if hd is not None:
                if np.array_equal(hd, h): ok += 1
                else: wrong += 1
        res.append(f"SNR={snr:.2f}:{ok:2d}/10")
    print(f"{name:28s} | cos={np.mean(cos_list):.4f} | " + " | ".join(res))
