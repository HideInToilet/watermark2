"""
Gate C Unified Core Library:
  - Strict physical GPU binding by NVIDIA UUID (Server 196 GPUs 0–3; Server 249 GPUs 5 & 7)
  - Bit-exact fast uint64 GF(2) solver inside BlindGSPP (with frozen mergesort tie-breaking
    and full-word PRC recovery tracking)
  - Geometry-Aware Measure-Preserving Magnitude Channels (AdjSwap, FarSwap, DCT-Shell,
    Tripwire-Full) with exact per-image energy ||z'-z||^2 and Haar-LL leakage logging
  - ONE Unified Blind Verifier (`verify_sample_blind`) for ALL conditions (clean, distorted,
    attack, live imprint, null RGB), separating blind verdict from post-hoc ground-truth audit
  - Frozen public orthogonal projections Q64 / Q128 + Asymmetric continuous-to-binary S_asym
    + Tripwire-WM Eq. 3 weighted LLR scorer (for Appendix D DINOv2+SemBind_128)
"""
import os
import sys
import math
import time
import hmac
import pickle
import hashlib
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

_PRC_EXTRA_249 = Path("/data0/liyanlei/watermark_research/envs/phase1_prc_extra")
if _PRC_EXTRA_249.exists() and str(_PRC_EXTRA_249) not in sys.path:
    sys.path.insert(0, str(_PRC_EXTRA_249))

import numpy as np
from scipy.stats import norm
from scipy.special import binom, erf
from scipy.sparse import csr_matrix
from scipy.fft import dctn, idctn

try:
    import galois
    from ldpc import bp_decoder
    HAS_PRC_DEPS = True
    GF = galois.GF(2)
except Exception:
    HAS_PRC_DEPS = False
    GF = None


# ---------------------------------------------------------------------------
# Strict UUID GPU Binding (Server 196 GPUs 0–3; Server 249 GPUs 5 & 7)
# ---------------------------------------------------------------------------
SERVER196_GPU0_UUID = "GPU-71ab6141-d73f-bb46-c691-043588feffa4"
SERVER196_GPU1_UUID = "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09"
SERVER196_GPU2_UUID = "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de"
SERVER196_GPU3_UUID = "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745"
SERVER196_AUTHORIZED_UUIDS = {
    0: SERVER196_GPU0_UUID,
    1: SERVER196_GPU1_UUID,
    2: SERVER196_GPU2_UUID,
    3: SERVER196_GPU3_UUID,
}
SERVER249_AUTHORIZED_UUIDS = {
    5: "GPU-e6f35928-0155-f121-e707-1eaf3c14965c",
    7: "GPU-9644fb82-cb6f-7311-8017-eaee41409bb7",
}


def detect_host_profile() -> str:
    if Path("/data0/liyanlei/watermark_research").exists():
        return "249"
    if Path("/data/liyanlei/watermark2_exp").exists():
        return "196"
    raise RuntimeError("Unrecognized host: neither /data0/liyanlei/watermark_research nor /data/liyanlei/watermark2_exp exists")


def get_host_paths(host: Optional[str] = None) -> Dict[str, Path]:
    h = host or detect_host_profile()
    if h == "249":
        root = Path("/data0/liyanlei/watermark_research")
        gatec = root / "exp_tripwire_beat/gateC_20261203"
        return {
            "host": Path("249"),
            "proto": root / "runs/unified_n200_v1/protocol.json",
            "dev50": root / "exp_tripwire_beat/gateAB_dev50",
            "covers": root / "datasets/coco_test2017_official/test2017",
            "sd21": root / "cache/huggingface/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c",
            "sd15_hub": root / "cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots",
            "sscd": root / "models/sscd/sscd_disc_mixup.torchscript.pt",
            "sembind_dir": root / "models/sembind",
            "sembind_code": root / "third_party/SemBind",
            "gatec_root": gatec,
            "manifest": gatec / "protocol/gateC_manifest_v1.json",
            "projs": gatec / "protocol/public_ortho_projs_v1.npz",
            "null2000": gatec / "protocol/null_2000_disjoint_249.json",
        }
    if h == "196":
        assets = Path("/data/liyanlei/watermark2_exp/gateC_assets")
        gatec = Path("/data/liyanlei/watermark2_exp/gateC")
        return {
            "host": Path("196"),
            "proto": assets / "protocol/protocol.json",
            "dev50": assets / "gateAB_dev50_subset",
            "covers": assets / "cross_covers_200",
            "sd21": Path("/data/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base"),
            "sd15_hub": Path("/data/liyanlei/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots"),
            "sscd": Path("/data/liyanlei/watermark2_exp/models/sscd_disc_mixup.torchscript.pt"),
            "sembind_dir": assets / "models/sembind",
            "sembind_code": assets / "sembind_code",
            "gatec_root": gatec,
            "manifest": assets / "protocol/gateC_manifest_v1.json",
            "projs": assets / "protocol/public_ortho_projs_v1.npz",
            "null2000": assets / "protocol/gateC_manifest_v1.json",  # reads key null_2000_disjoint
        }
    raise ValueError(f"Unsupported host profile: {h}")


def bind_authorized_gpu(gpu_slot: int, host: Optional[str] = None) -> str:
    h = host or detect_host_profile()
    if h == "249":
        assert gpu_slot in SERVER249_AUTHORIZED_UUIDS, (
            f"Server 249 authorized GPUs are {sorted(SERVER249_AUTHORIZED_UUIDS)}, got {gpu_slot}"
        )
        os.environ["HF_HOME"] = "/data0/liyanlei/watermark_research/cache/huggingface"
        return bind_gpu_by_uuid(SERVER249_AUTHORIZED_UUIDS[gpu_slot])
    assert gpu_slot in SERVER196_AUTHORIZED_UUIDS, (
        f"Server 196 authorized GPUs are {sorted(SERVER196_AUTHORIZED_UUIDS)}, got {gpu_slot}"
    )
    os.environ["HF_HOME"] = "/data/liyanlei/huggingface"
    return bind_gpu_by_uuid(SERVER196_AUTHORIZED_UUIDS[gpu_slot])


def bind_249_gpu(gpu_slot: int) -> str:
    return bind_authorized_gpu(gpu_slot, host="249")


def bind_gpu_by_uuid(expected_uuid: str = SERVER196_GPU2_UUID) -> str:
    """
    Bind CUDA_VISIBLE_DEVICES to an exact GPU UUID BEFORE torch CUDA init,
    then verify via nvidia-smi + torch that the resolved device is exact.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = expected_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    assert torch.cuda.is_available(), "CUDA is not available after UUID bind!"
    assert torch.cuda.device_count() == 1, f"Expected exactly 1 visible GPU, got {torch.cuda.device_count()}"
    props = torch.cuda.get_device_properties(0)
    # Cross-check UUID via torch device properties if available (PyTorch 2.x exposes props.uuid)
    resolved_uuid = f"GPU-{props.uuid}" if hasattr(props, "uuid") and props.uuid is not None else None
    if resolved_uuid is not None:
        assert resolved_uuid.lower() == expected_uuid.lower(), (
            f"Resolved GPU UUID mismatch: expected {expected_uuid}, got {resolved_uuid}"
        )
    else:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip().splitlines()
        assert expected_uuid in [x.strip() for x in out], f"UUID {expected_uuid} not found in nvidia-smi"
    return f"{props.name} ({expected_uuid})"


# ---------------------------------------------------------------------------
# Bit-Exact Fast uint64 GF(2) Row-Reduction + Linear Solve (k <= 127)
# ---------------------------------------------------------------------------
def _pack_gf2_matrix(G_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-pack binary matrix G_u8 (n, k) with k <= 127 into two uint64 arrays (lo, hi)."""
    n, k = G_u8.shape
    assert 1 <= k <= 127, f"Supports 1 <= k <= 127, got {k}"
    k_lo = min(k, 64)
    w_lo = np.uint64(1) << np.arange(k_lo, dtype=np.uint64)
    lo = (G_u8[:, :k_lo].astype(np.uint64) * w_lo).sum(axis=1, dtype=np.uint64)
    if k > 64:
        k_hi = k - 64
        w_hi = np.uint64(1) << np.arange(k_hi, dtype=np.uint64)
        hi = (G_u8[:, 64:].astype(np.uint64) * w_hi).sum(axis=1, dtype=np.uint64)
    else:
        hi = np.zeros(n, dtype=np.uint64)
    return lo, hi


def gf2_row_reduce_and_solve_packed(
    lo_ord: np.ndarray,
    hi_ord: np.ndarray,
    x_u8_ord: np.ndarray,
    k: int,
) -> Optional[np.ndarray]:
    """
    Bit-for-bit identical to _boolean_row_reduce(G_ord) + GF(2) solve on top k rows,
    even for noisy / inconsistent x_u8_ord and rank-deficient matrices (returns None).
    Supports 1 <= k <= 127.
    """
    assert 1 <= k <= 127, f"Supports 1 <= k <= 127, got {k}"
    lo_work = lo_ord.copy()
    hi_work = hi_ord.copy()
    if k < 64:
        rhs_in_hi = False
        rhs_bit = np.uint64(1) << np.uint64(k)
        lo_work |= x_u8_ord.astype(np.uint64) * rhs_bit
    else:
        rhs_in_hi = True
        rhs_bit = np.uint64(1) << np.uint64(k - 64)
        hi_work |= x_u8_ord.astype(np.uint64) * rhs_bit

    for j in range(k):
        if j < 64:
            bit = np.uint64(1) << np.uint64(j)
            nz = np.flatnonzero(lo_work[j:] & bit)
        else:
            bit = np.uint64(1) << np.uint64(j - 64)
            nz = np.flatnonzero(hi_work[j:] & bit)
        if nz.size == 0:
            return None
        piv = j + int(nz[0])
        if piv != j:
            lo_work[j], lo_work[piv] = lo_work[piv], lo_work[j]
            hi_work[j], hi_work[piv] = hi_work[piv], hi_work[j]
        pj_lo = lo_work[j]
        pj_hi = hi_work[j]
        if j < 64:
            mask = (lo_work & bit) != 0
        else:
            mask = (hi_work & bit) != 0
        mask[j] = False
        lo_work[mask] ^= pj_lo
        hi_work[mask] ^= pj_hi

    if rhs_in_hi:
        return ((hi_work[:k] & rhs_bit) != 0).astype(np.uint8)
    return ((lo_work[:k] & rhs_bit) != 0).astype(np.uint8)


def gf2_row_reduce_and_solve_fast(G_u8_ord: np.ndarray, x_u8_ord: np.ndarray) -> Optional[np.ndarray]:
    lo, hi = _pack_gf2_matrix(G_u8_ord)
    return gf2_row_reduce_and_solve_packed(lo, hi, x_u8_ord, G_u8_ord.shape[1])


def _boolean_row_reduce_ref(A):
    """Reference galois GF(2) greedy row selection (for parity testing)."""
    n, k = A.shape
    A_rr = A.copy()
    perm = np.arange(n)
    for j in range(k):
        idxs = j + np.nonzero(A_rr[j:, j])[0]
        if idxs.size == 0:
            return None
        A_rr[[j, idxs[0]]] = A_rr[[idxs[0], j]]
        perm[j], perm[idxs[0]] = perm[idxs[0]], perm[j]
        A_rr[idxs[1:]] += A_rr[j]
    return perm[:k]


# ---------------------------------------------------------------------------
# CRC-24C & Exact Log-Domain Fast-SCL Polar Codec
# ---------------------------------------------------------------------------
CRC24C_POLY = 0x1B2B117


def crc24c_bits(msg_bits: np.ndarray) -> np.ndarray:
    reg = 0xFFFFFF
    for b in msg_bits.astype(np.uint8):
        top = (reg >> 23) & 1
        reg = ((reg << 1) & 0xFFFFFF) | int(b)
        if top:
            reg ^= (CRC24C_POLY & 0xFFFFFF)
    for _ in range(24):
        top = (reg >> 23) & 1
        reg = (reg << 1) & 0xFFFFFF
        if top:
            reg ^= (CRC24C_POLY & 0xFFFFFF)
    return np.array([(reg >> (23 - i)) & 1 for i in range(24)], dtype=np.uint8)


def crc24c_check(bits_with_crc: np.ndarray) -> bool:
    h_len = len(bits_with_crc) - 24
    return bool(np.array_equal(crc24c_bits(bits_with_crc[:h_len]), bits_with_crc[h_len:]))


def _phi(x: float) -> float:
    if x < 10.0:
        return math.exp(-0.4527 * (x ** 0.86) + 0.0218)
    return math.sqrt(math.pi / x) * math.exp(-x / 4.0) * (1.0 - 10.0 / (7.0 * x))


def _phi_inv(y: float) -> float:
    if y >= 1.0 - 1e-15:
        return 0.0
    if y <= 1e-300:
        return 1000.0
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
    assert N > 0 and (N & (N - 1)) == 0, f"N must be power of 2, got {N}"
    n = int(round(math.log2(N)))
    means = [float(design_llr)]
    for _ in range(n):
        nxt = []
        for m in means:
            p = _phi(m)
            p_minus = 1.0 - (1.0 - p) * (1.0 - p)
            nxt.append(_phi_inv(p_minus))
            nxt.append(2.0 * m)
        means = nxt
    top_idx = np.argsort(np.array(means, dtype=np.float64), kind="mergesort")[-K:]
    is_info = np.zeros(N, dtype=bool)
    is_info[top_idx] = True
    return is_info


def polar_encode_recursive(u: np.ndarray) -> np.ndarray:
    N = len(u)
    x = u.astype(np.uint8).copy()
    step = 1
    while step < N:
        xv = x.reshape(-1, 2, step)
        xv[:, 0, :] ^= xv[:, 1, :]
        step *= 2
    return x


class FastSCLPolarCodec:
    def __init__(self, N: int, msg_bits: int, crc_bits: int = 24, design_llr: float = 0.5, list_size: int = 8):
        self.N = N
        self.msg_bits = msg_bits
        self.crc_bits = crc_bits
        self.K = msg_bits + crc_bits
        self.list_size = list_size
        self.is_info = polar_info_set_ga(N, self.K, design_llr=design_llr)
        self.info_idx = np.flatnonzero(self.is_info)
        self._node_info = {}
        self._precompute_tree(0, N)

    def _precompute_tree(self, lo: int, hi: int):
        sub = self.is_info[lo:hi]
        cnt = int(sub.sum())
        if cnt == 0:
            self._node_info[(lo, hi)] = "R0"
        elif hi - lo > 1 and cnt == 1 and bool(sub[-1]):
            self._node_info[(lo, hi)] = "REP"
        elif hi - lo == 1:
            self._node_info[(lo, hi)] = "LEAF_INFO"
        else:
            self._node_info[(lo, hi)] = "SPLIT"
            mid = (lo + hi) // 2
            self._precompute_tree(lo, mid)
            self._precompute_tree(mid, hi)

    def encode(self, h_bits: np.ndarray) -> np.ndarray:
        h = np.asarray(h_bits, dtype=np.uint8).ravel()
        assert len(h) == self.msg_bits
        payload = np.concatenate([h, crc24c_bits(h)]) if self.crc_bits == 24 else h
        u = np.zeros(self.N, dtype=np.uint8)
        u[self.info_idx] = payload
        return polar_encode_recursive(u)

    @staticmethod
    def _boxplus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        abs_a = np.abs(a)
        abs_b = np.abs(b)
        min_ab = np.minimum(abs_a, abs_b)
        sgn = np.where((a >= 0) == (b >= 0), 1.0, -1.0)
        corr = np.log1p(np.exp(-np.minimum(np.abs(a + b), 30.0))) - np.log1p(
            np.exp(-np.minimum(np.abs(a - b), 30.0))
        )
        return sgn * min_ab + corr

    def decode(self, llr: np.ndarray, list_size: Optional[int] = None):
        L_max = self.list_size if list_size is None else list_size
        llr_in = np.asarray(llr, dtype=np.float64).reshape(1, self.N)
        if not np.all(np.isfinite(llr_in)):
            return None, None
        pm = np.zeros(1, dtype=np.float64)
        info_hist = np.zeros((1, self.K), dtype=np.uint8)
        info_pos = [0]

        def recurse_tracked(cur_llr, cur_pm, cur_hist, lo, hi):
            ntype = self._node_info[(lo, hi)]
            m = hi - lo
            cur_L = cur_llr.shape[0]
            if ntype == "R0":
                pen = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                return np.zeros((cur_L, m), dtype=np.uint8), cur_pm + pen, cur_hist, np.arange(cur_L, dtype=np.int32)
            if ntype in ("REP", "LEAF_INFO"):
                pen0 = np.sum(np.logaddexp(0.0, -cur_llr), axis=1)
                pen1 = np.sum(np.logaddexp(0.0, cur_llr), axis=1)
                all_pm = np.concatenate([cur_pm + pen0, cur_pm + pen1])
                all_parent = np.concatenate([np.arange(cur_L, dtype=np.int32), np.arange(cur_L, dtype=np.int32)])
                all_bit = np.concatenate([np.zeros(cur_L, dtype=np.uint8), np.ones(cur_L, dtype=np.uint8)])
                if len(all_pm) > L_max:
                    keep = np.argpartition(all_pm, L_max)[:L_max]
                    keep = keep[np.argsort(all_pm[keep], kind="mergesort")]
                else:
                    keep = np.argsort(all_pm, kind="mergesort")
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
            s_left, pm_l, hist_l, anc_l = recurse_tracked(self._boxplus(a, b), cur_pm, cur_hist, lo, mid)
            a_l = a[anc_l]
            b_l = b[anc_l]
            llr_right = b_l + np.where(s_left == 0, a_l, -a_l)
            s_right, pm_r, hist_r, anc_r = recurse_tracked(llr_right, pm_l, hist_l, mid, hi)
            s_left_r = s_left[anc_r]
            return np.concatenate([s_left_r ^ s_right, s_right], axis=1), pm_r, hist_r, anc_l[anc_r]

        _, final_pm, final_hist, _ = recurse_tracked(llr_in, pm, info_hist, 0, self.N)
        for idx in np.argsort(final_pm, kind="mergesort"):
            cand = final_hist[idx]
            if self.crc_bits == 24:
                if crc24c_check(cand):
                    return cand[: self.msg_bits].copy(), float(final_pm[idx])
            else:
                return cand[: self.msg_bits].copy(), float(final_pm[idx])
        return None, None


# ---------------------------------------------------------------------------
# Real Blind GS++ Sign Layer (Fast uint64 GF(2) + Frozen Sort + Full-Word Audit)
# ---------------------------------------------------------------------------
class BlindGSPP:
    HALF = 8192
    INDEX_BITS = 32
    OWNER_BITS = 256
    GS_REPS = 32
    # Exact binomial tail: P(Bin(8192, 0.5) >= 4312) = 9.5381e-7 < 1e-6
    GS_RAW_THRESH = 4312
    GS_MAJ_THRESH = 167

    def __init__(self, key_dict: Dict[str, Any], use_fast_gf2: bool = True):
        assert HAS_PRC_DEPS, "BlindGSPP requires ldpc and galois"
        self.G_u8 = np.asarray(key_dict["G_u8"], dtype=np.uint8)
        self.G = GF(self.G_u8)
        self._G_lo, self._G_hi = _pack_gf2_matrix(self.G_u8)
        self.H = csr_matrix(
            (key_dict["H_data"], key_dict["H_indices"], key_dict["H_indptr"]),
            shape=tuple(key_dict["H_shape"]),
        )
        self.otp_u8 = np.asarray(key_dict["otp_u8"], dtype=np.uint8)
        self.otp = GF(self.otp_u8)
        self.g = int(key_dict["g"])
        self.t = int(key_dict["t"])
        self.k_total = self.G_u8.shape[1]
        self.noise_rate = float(key_dict["noise_rate"])
        self.max_bp_iter = int(key_dict["max_bp_iter"])
        self.sk_c = bytes(key_dict["sk_c"])
        self.owner_s = np.asarray(key_dict["owner_s"], dtype=np.uint8)
        self.owner_rep = np.tile(self.owner_s, self.GS_REPS)
        self.k_prng = bytes(key_dict["k_prng"])
        self.key_id = str(key_dict.get("key_id", "legacy"))
        self._otp_sign = 1.0 - 2.0 * self.otp_u8.astype(np.float64)
        self._key_dict = key_dict
        self.use_fast_gf2 = use_fast_gf2

    @classmethod
    def keygen_fresh(cls, key_id: str, secret_entropy: Optional[bytes] = None, t: int = 3) -> "BlindGSPP":
        """Cryptographic key generation from OS CSPRNG (or explicit 32-byte secret entropy) with domain separation."""
        assert HAS_PRC_DEPS, "BlindGSPP.keygen_fresh requires ldpc and galois"
        if secret_entropy is None:
            secret_entropy = os.urandom(32)
        assert len(secret_entropy) >= 32
        root = hashlib.sha256(b"gateC|gspp|v1|" + key_id.encode("utf-8") + b"|" + secret_entropy).digest()
        prc_seed = int.from_bytes(hashlib.sha256(root + b"|prc_keygen").digest()[:16], "big")
        rng = np.random.default_rng(prc_seed)

        n = cls.HALF
        secpar = int(np.log2(binom(n, t)))  # 36
        g = secpar
        noise_rate = float(1.0 - 2.0 ** (-secpar / (g ** 2)))  # ~0.01907
        k = cls.INDEX_BITS + g  # 68
        r = n - k - secpar      # 8088

        G_mat = GF(rng.integers(0, 2, size=(n, k), dtype=np.uint8))
        row_indices, col_indices, data = [], [], []
        for row in range(r):
            chosen = rng.choice(n - r + row, t - 1, replace=False)
            chosen = np.append(chosen, n - r + row)
            row_indices.extend([row] * t)
            col_indices.extend(chosen.tolist())
            data.extend([1] * t)
            G_mat[n - r + row] = G_mat[chosen[:-1]].sum(axis=0)
        H_mat = csr_matrix((np.array(data, dtype=np.uint8), (row_indices, col_indices)), shape=(r, n))

        otp = GF(rng.integers(0, 2, size=n, dtype=np.uint8))
        perm = rng.permutation(n)
        G_mat = G_mat[perm]
        otp = otp[perm]
        H_mat = H_mat[:, perm].tocsr()
        max_bp_iter = int(np.log(n) / np.log(t))

        sk_c = hashlib.sha256(root + b"|sk_c|" + key_id.encode("utf-8")).digest()
        k_prng = hashlib.sha256(root + b"|k_prng|" + key_id.encode("utf-8")).digest()
        owner_s = (np.frombuffer(hashlib.shake_256(root + b"|owner_s|" + key_id.encode("utf-8")).digest(cls.OWNER_BITS), dtype=np.uint8) & 1)

        key_dict = {
            "key_id": key_id,
            "G_u8": np.array(G_mat, dtype=np.uint8),
            "H_data": H_mat.data,
            "H_indices": H_mat.indices,
            "H_indptr": H_mat.indptr,
            "H_shape": H_mat.shape,
            "otp_u8": np.array(otp, dtype=np.uint8),
            "g": g,
            "t": t,
            "noise_rate": noise_rate,
            "max_bp_iter": max_bp_iter,
            "sk_c": sk_c,
            "owner_s": owner_s,
            "k_prng": k_prng,
        }
        return cls(key_dict)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._key_dict, f)

    @classmethod
    def load(cls, path: Path, use_fast_gf2: bool = True) -> "BlindGSPP":
        with open(path, "rb") as f:
            return cls(pickle.load(f), use_fast_gf2=use_fast_gf2)

    @staticmethod
    def _int_to_bits32(index_i: int) -> np.ndarray:
        assert 0 <= index_i < (1 << 32)
        return np.array([(index_i >> (31 - b)) & 1 for b in range(32)], dtype=np.uint8)

    @staticmethod
    def _bits32_to_int(bits: np.ndarray) -> int:
        v = 0
        for b in bits[:32]:
            v = (v << 1) | int(b)
        return v

    def _gs_stream_bits(self, index_i: int) -> np.ndarray:
        raw = hashlib.shake_256(b"gs++|stream|" + int(index_i).to_bytes(4, "big") + self.sk_c).digest(self.HALF)
        return (np.frombuffer(raw, dtype=np.uint8) & 1).astype(np.uint8)

    def encode_signs(self, index_i: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (sigma_written, sigma_noiseless, prc_payload_68_u8)."""
        g_rand = rng.integers(0, 2, size=self.g, dtype=np.uint8)
        idx_bits = self._int_to_bits32(index_i)
        payload_u8 = np.concatenate([g_rand, idx_bits]).astype(np.uint8)
        c_prc = ((self.G_u8 @ payload_u8) & 1 ^ self.otp_u8).astype(np.uint8)
        err = rng.binomial(1, self.noise_rate, size=self.HALF).astype(np.uint8)
        bits_1_written = c_prc ^ err
        stream = self._gs_stream_bits(index_i)
        bits_2 = self.owner_rep ^ stream
        s_written = np.concatenate([1.0 - 2.0 * bits_1_written, 1.0 - 2.0 * bits_2]).astype(np.float64)
        s_noiseless = np.concatenate([1.0 - 2.0 * c_prc, 1.0 - 2.0 * bits_2]).astype(np.float64)
        return s_written, s_noiseless, payload_u8

    def decode_blind(self, z_hat_1d: np.ndarray, default_var: float = 1.5, return_debug: bool = False) -> Dict[str, Any]:
        z_arr = np.asarray(z_hat_1d, dtype=np.float64).reshape(-1)
        if len(z_arr) != 2 * self.HALF or not np.all(np.isfinite(z_arr)):
            return {"detected": False, "index_hat": None, "sigma_hat": None, "prc_payload_hat": None, "gs_raw_match": 0, "gs_maj_match": 0, "invalid_input": True}

        z1 = z_arr[: self.HALF]
        z2 = z_arr[self.HALF :]
        denom = math.sqrt(2.0 * default_var * (1.0 + default_var))
        post = erf(z1 / denom)
        post = (1.0 - 2.0 * self.noise_rate) * self._otp_sign * post
        channel_probs = np.clip((1.0 - np.abs(post)) / 2.0, 1e-6, 1.0 - 1e-6)
        x_rec = ((1.0 - np.sign(post)) // 2).astype(np.uint8)
        x_rec[post == 0] = 0

        bpd = bp_decoder(self.H, channel_probs=channel_probs, max_iter=self.max_bp_iter, bp_method="product_sum")
        x_dec = bpd.decode(x_rec).astype(np.uint8)
        lpr = np.clip(bpd.log_prob_ratios, -40.0, 40.0)
        bpd_probs = 1.0 / (1.0 + np.exp(lpr))
        conf = 2.0 * np.abs(0.5 - bpd_probs)
        # Frozen deterministic tie-breaking sort (mergesort preserves index order on ties)
        order = np.argsort(-conf, kind="mergesort")

        if self.use_fast_gf2:
            rec_u8 = gf2_row_reduce_and_solve_packed(self._G_lo[order], self._G_hi[order], x_dec[order], self.k_total)
        else:
            G_ord = self.G[order]
            top_rows = _boolean_row_reduce_ref(G_ord)
            if top_rows is None:
                rec_u8 = None
            else:
                rec_u8 = np.array(np.linalg.solve(G_ord[top_rows], GF(x_dec[order][top_rows])), dtype=np.uint8)

        if rec_u8 is None:
            out = {"detected": False, "index_hat": None, "sigma_hat": None, "prc_payload_hat": None, "gs_raw_match": 0, "gs_maj_match": 0}
            if return_debug:
                out["order"] = order
                out["x_dec"] = x_dec
            return out

        idx_hat = self._bits32_to_int(rec_u8[self.g : self.g + self.INDEX_BITS])
        stream_hat = self._gs_stream_bits(idx_hat)
        obs_bits_2 = (z2 < 0.0).astype(np.uint8)
        dec_bits_2 = obs_bits_2 ^ stream_hat
        raw_match = int(np.sum(dec_bits_2 == self.owner_rep))
        maj_bits = (dec_bits_2.reshape(self.GS_REPS, self.OWNER_BITS).sum(axis=0) > (self.GS_REPS // 2)).astype(np.uint8)
        maj_match = int(np.sum(maj_bits == self.owner_s))

        if raw_match < self.GS_RAW_THRESH:
            out = {
                "detected": False,
                "index_hat": None,
                "sigma_hat": None,
                "prc_payload_hat": None,
                "gs_raw_match": raw_match,
                "gs_maj_match": maj_match,
                "raw_idx_candidate": idx_hat,
            }
            if return_debug:
                out["order"] = order
                out["x_dec"] = x_dec
                out["rec_u8"] = rec_u8
            return out

        c_prc_hat = ((self.G_u8 @ rec_u8) & 1 ^ self.otp_u8).astype(np.uint8)
        bits_2_hat = self.owner_rep ^ stream_hat
        sigma_hat = np.concatenate([1.0 - 2.0 * c_prc_hat, 1.0 - 2.0 * bits_2_hat]).astype(np.float64)
        out = {
            "detected": True,
            "index_hat": idx_hat,
            "sigma_hat": sigma_hat,
            "prc_payload_hat": rec_u8.copy(),
            "gs_raw_match": raw_match,
            "gs_maj_match": maj_match,
        }
        if return_debug:
            out["order"] = order
            out["x_dec"] = x_dec
        return out


# ---------------------------------------------------------------------------
# Orthogonal 2D-DCT, Half-Normal Quantile Maps, Pair Finders, & 2D Reference Stats
# ---------------------------------------------------------------------------
def latent_to_dct(z_4x64x64: np.ndarray) -> np.ndarray:
    arr = np.asarray(z_4x64x64, dtype=np.float64).reshape(4, 64, 64)
    out = np.empty_like(arr)
    for c in range(4):
        out[c] = dctn(arr[c], type=2, norm="ortho")
    return out.reshape(-1)


def dct_to_latent(w_1d: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_1d, dtype=np.float64).reshape(4, 64, 64)
    out = np.empty_like(arr)
    for c in range(4):
        out[c] = idctn(arr[c], type=2, norm="ortho")
    return out.reshape(4, 64, 64)


def dct_radial_grid() -> np.ndarray:
    u = np.arange(64, dtype=np.float64)[:, None]
    v = np.arange(64, dtype=np.float64)[None, :]
    r = np.sqrt(u * u + v * v)
    return np.broadcast_to(r[None, :, :], (4, 64, 64)).reshape(-1).copy()


def halfnorm_cdf(a: np.ndarray) -> np.ndarray:
    return np.clip(2.0 * norm.cdf(a) - 1.0, 1e-12, 1.0 - 1e-12)


def halfnorm_ppf(u: np.ndarray) -> np.ndarray:
    return norm.ppf(0.5 * (1.0 + np.clip(u, 1e-12, 1.0 - 1e-12)))


def quantile_flip(a: np.ndarray, K: int = 1) -> np.ndarray:
    u = halfnorm_cdf(a)
    if K == 1:
        uf = 1.0 - u
    else:
        k_idx = np.minimum(np.floor(u * K).astype(np.int64), K - 1)
        uf = (2.0 * k_idx + 1.0) / float(K) - u
    return halfnorm_ppf(uf)


def keyed_mag_streams(index_i: int, k_prng: bytes, d: int = 16384):
    seed_in = k_prng + b"|idx|" + int(index_i).to_bytes(4, "big")
    u_raw = hashlib.shake_256(seed_in + b"|mag").digest(d * 8)
    u = (np.frombuffer(u_raw, dtype=np.uint64).astype(np.float64) + 0.5) / (2.0 ** 64)
    mag_ref = halfnorm_ppf(u)

    pi_raw = hashlib.shake_256(seed_in + b"|otp").digest(d)
    pi = (np.frombuffer(pi_raw, dtype=np.uint8) & 1).astype(np.uint8)

    perm_seed = int.from_bytes(hashlib.shake_256(seed_in + b"|perm").digest(8), "big")
    perm = np.random.default_rng(perm_seed).permutation(d)

    pair_seed = int.from_bytes(hashlib.shake_256(seed_in + b"|pair_perm").digest(8), "big")
    return mag_ref, pi, perm, pair_seed


def find_same_sign_adj_pairs(sigma_noiseless: np.ndarray) -> np.ndarray:
    s = sigma_noiseless.reshape(4, 64, 64)
    grid = np.arange(16384, dtype=np.int64).reshape(4, 64, 64)
    pairs = []
    for c in range(4):
        for r in range(0, 64, 2):
            for col in range(0, 64, 2):
                s00, s01 = s[c, r, col], s[c, r, col + 1]
                s10, s11 = s[c, r + 1, col], s[c, r + 1, col + 1]
                i00, i01 = grid[c, r, col], grid[c, r, col + 1]
                i10, i11 = grid[c, r + 1, col], grid[c, r + 1, col + 1]
                u0 = u1 = u2 = u3 = False
                if s00 == s01:
                    pairs.append((i00, i01))
                    u0 = u1 = True
                if s10 == s11:
                    pairs.append((i10, i11))
                    u2 = u3 = True
                if (not u0) and (not u2) and s00 == s10:
                    pairs.append((i00, i10))
                    u0 = u2 = True
                if (not u1) and (not u3) and s01 == s11:
                    pairs.append((i01, i11))
                    u1 = u3 = True
    return np.array(pairs, dtype=np.int64)


def find_same_sign_far_pairs(sigma_noiseless: np.ndarray, pair_seed: int) -> np.ndarray:
    s = sigma_noiseless.reshape(4, 64, 64)
    grid = np.arange(16384, dtype=np.int64).reshape(4, 64, 64)
    pairs = []
    for c in range(4):
        for r in range(32):
            for col in range(0, 64, 2):
                r2 = r + 32
                c2_0 = (col + 32) % 64
                c2_1 = (col + 33) % 64
                sA, sB = s[c, r, col], s[c, r2, c2_0]
                sC, sD = s[c, r, col + 1], s[c, r2, c2_1]
                iA, iB = grid[c, r, col], grid[c, r2, c2_0]
                iC, iD = grid[c, r, col + 1], grid[c, r2, c2_1]
                uA = uB = uC = uD = False
                if sA == sB:
                    pairs.append((iA, iB))
                    uA = uB = True
                if sC == sD:
                    pairs.append((iC, iD))
                    uC = uD = True
                if (not uA) and (not uD) and sA == sD:
                    pairs.append((iA, iD))
                    uA = uD = True
                if (not uC) and (not uB) and sC == sB:
                    pairs.append((iC, iB))
                    uC = uB = True
    return np.array(pairs, dtype=np.int64)


def haar_ll_2x2(z_4x64x64: np.ndarray) -> np.ndarray:
    """Exact 2x2 Haar LL approximation subband (4, 32, 32) = 0.5 * sum over each 2x2 tile."""
    z = np.asarray(z_4x64x64, dtype=np.float64).reshape(4, 32, 2, 32, 2)
    return 0.5 * z.sum(axis=(2, 4))


_GAP_QUANTILE_TABLE = {
    0.00: 0.0000, 0.30: 0.2932, 0.35: 0.3490, 0.40: 0.4079, 0.45: 0.4706,
    0.50: 0.5380, 0.55: 0.6114, 0.60: 0.6924, 0.65: 0.7830, 0.70: 0.8861,
    0.75: 1.0063, 0.80: 1.1507, 0.85: 1.3324, 0.88: 1.4694, 0.90: 1.5790,
    0.92: 1.7115, 0.95: 1.9765, 1.00: 1e9,
}


def tail_flip_threshold_for_fraction(frac: float) -> float:
    q = 0.5 * frac
    g_lo = float(halfnorm_ppf(np.array([q]))[0])
    g_hi = float(halfnorm_ppf(np.array([1.0 - q]))[0])
    return g_hi - g_lo


def compute_2d_ref_stats(
    z_hat_1d: np.ndarray,
    sigma_hat: np.ndarray,
    mag_ref: np.ndarray,
    untouched_idx: np.ndarray,
    perm: np.ndarray,
    a_bar_all: np.ndarray,
) -> Dict[str, float]:
    u_signed = sigma_hat * z_hat_1d
    uc = u_signed - np.mean(u_signed)
    ac = a_bar_all - np.mean(a_bar_all)
    T_orig = math.sqrt(len(u_signed)) * float(
        np.sum(uc * ac) / (math.sqrt(float(np.sum(uc * uc) * np.sum(ac * ac))) + 1e-12)
    )
    if len(untouched_idx) < 512:
        return {
            "T_orig": T_orig, "T_pos": T_orig,
            "Z1_all": T_orig, "Z2_all": 0.0,
            "Z1_pos": T_orig, "Z2_pos": 0.0,
            "n_ref_stat": 0,
        }
    untouched_mask = np.zeros(len(mag_ref), dtype=bool)
    untouched_mask[untouched_idx] = True
    ordered_ref = perm[untouched_mask[perm]]
    n_scale = min(2048, len(ordered_ref) // 4)
    r_scale = ordered_ref[:n_scale]
    r_stat = ordered_ref[n_scale:]

    u_sc = u_signed[r_scale]
    g_sc = mag_ref[r_scale]
    alpha_ref = float(np.clip(np.sum(u_sc * g_sc) / (np.sum(g_sc * g_sc) + 1e-12), 0.25, 3.5))
    alpha_med = float(np.clip(np.median(np.abs(z_hat_1d[r_scale])) / 0.67448975, 0.25, 3.5))

    def _corr_z(a_arr: np.ndarray, b_arr: np.ndarray) -> float:
        if len(a_arr) < 32:
            return 0.0
        a0 = a_arr - np.mean(a_arr)
        b0 = b_arr - np.mean(b_arr)
        denom = math.sqrt(float(np.sum(a0 * a0) * np.sum(b0 * b0))) + 1e-12
        return math.sqrt(len(a_arr)) * float(np.sum(a0 * b0) / denom)

    g_st = mag_ref[r_stat]
    u_st = u_signed[r_stat]
    z_abs_st = np.abs(z_hat_1d[r_stat])
    pos_m = u_st > 0.0
    T_pos = _corr_z(u_st[pos_m], g_st[pos_m])

    u_cdf = 2.0 * halfnorm_cdf(g_st) - 1.0
    v_cdf = 2.0 * halfnorm_cdf(z_abs_st / alpha_med) - 1.0
    Z1_all = _corr_z(u_cdf, v_cdf)
    Z2_all = _corr_z(u_cdf * u_cdf, v_cdf * v_cdf)

    u_cdf_p = u_cdf[pos_m]
    v_cdf_p = 2.0 * halfnorm_cdf(u_st[pos_m] / alpha_ref) - 1.0
    Z1_pos = _corr_z(u_cdf_p, v_cdf_p)
    Z2_pos = _corr_z(u_cdf_p * u_cdf_p, v_cdf_p * v_cdf_p)

    return {
        "T_orig": T_orig, "T_pos": T_pos,
        "Z1_all": Z1_all, "Z2_all": Z2_all,
        "Z1_pos": Z1_pos, "Z2_pos": Z2_pos,
        "n_ref_stat": int(len(r_stat)),
    }


class MagnitudeChannel:
    def __init__(
        self,
        kind: str,
        M: int,
        msg_bits: int,
        gap_lo_q: float = 0.0,
        gap_hi_q: float = 1.0,
        tail_frac: float = 0.25,
        r_min: float = 24.0,
        r_max: float = 999.0,
        K_strat: int = 1,
        list_size: int = 8,
    ):
        self.kind = kind
        self.M = M
        self.msg_bits = msg_bits
        self.gap_lo_q = gap_lo_q
        self.gap_hi_q = gap_hi_q
        self.gap_lo = _GAP_QUANTILE_TABLE[gap_lo_q] if gap_lo_q in _GAP_QUANTILE_TABLE else float(gap_lo_q)
        self.gap_hi = _GAP_QUANTILE_TABLE[gap_hi_q] if gap_hi_q in _GAP_QUANTILE_TABLE else float(gap_hi_q)
        self.tail_frac = tail_frac
        self.tail_tau = tail_flip_threshold_for_fraction(tail_frac) if kind in ("tail_sparse", "dct_tail") else 0.0
        self.r_min = r_min
        self.r_max = r_max
        self.K_strat = K_strat
        self.is_dct = kind in ("dct_tail", "dct_strat")
        self.codec = FastSCLPolarCodec(N=M, msg_bits=msg_bits, crc_bits=24, design_llr=0.5, list_size=list_size)
        self._r_grid = dct_radial_grid() if self.is_dct else None

    def _select_slots(self, sigma_noiseless: np.ndarray, mag_ref: np.ndarray, perm: np.ndarray, pair_seed: int):
        d = len(mag_ref)
        if self.kind == "tripwire_full":
            return {"mode": "single", "active": np.arange(d, dtype=np.int64), "fallback": False, "K": 1}
        if self.kind == "tail_sparse":
            g_flip = quantile_flip(mag_ref, K=self.K_strat)
            gaps = np.abs(mag_ref - g_flip)
            elig = perm[gaps[perm] >= self.tail_tau]
            if len(elig) < self.M:
                return {"mode": "single", "active": np.array([], dtype=np.int64), "fallback": True, "K": self.K_strat}
            return {"mode": "single", "active": elig[: self.M], "fallback": False, "K": self.K_strat}
        if self.kind in ("dct_tail", "dct_strat"):
            shell_mask = (self._r_grid >= self.r_min) & (self._r_grid <= self.r_max)
            shell_perm = perm[shell_mask[perm]]
            if self.kind == "dct_tail":
                g_flip = quantile_flip(mag_ref, K=1)
                gaps = np.abs(mag_ref - g_flip)
                elig = shell_perm[gaps[shell_perm] >= self.tail_tau]
                k_use = 1
            else:
                elig = shell_perm
                k_use = self.K_strat
            if len(elig) < self.M:
                return {"mode": "single", "active": np.array([], dtype=np.int64), "fallback": True, "K": k_use}
            return {"mode": "single", "active": elig[: self.M], "fallback": False, "K": k_use}
        if self.kind in ("adjswap", "farswap"):
            pairs = (
                find_same_sign_adj_pairs(sigma_noiseless)
                if self.kind == "adjswap"
                else find_same_sign_far_pairs(sigma_noiseless, pair_seed)
            )
            order = np.random.default_rng(pair_seed).permutation(len(pairs))
            p_ord = pairs[order]
            gaps = np.abs(mag_ref[p_ord[:, 0]] - mag_ref[p_ord[:, 1]])
            elig = p_ord[(gaps >= self.gap_lo) & (gaps <= self.gap_hi)]
            if len(elig) < self.M:
                return {"mode": "pair", "pairs": np.zeros((0, 2), dtype=np.int64), "fallback": True}
            return {"mode": "pair", "pairs": elig[: self.M], "fallback": False}
        raise ValueError(f"Unknown channel kind: {self.kind}")

    @staticmethod
    def slot_signature(sel: Dict[str, Any]) -> str:
        if sel["fallback"]:
            return "FALLBACK"
        arr = sel["active"] if sel["mode"] == "single" else sel["pairs"]
        return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int64).tobytes()).hexdigest()[:16]

    def embed(
        self,
        index_i: int,
        k_prng: bytes,
        sigma_written: np.ndarray,
        sigma_noiseless: np.ndarray,
        h_bits: np.ndarray,
    ) -> Dict[str, Any]:
        mag_ref, pi, perm, pair_seed = keyed_mag_streams(index_i, k_prng, d=16384)
        sel = self._select_slots(sigma_noiseless, mag_ref, perm, pair_seed)
        mag_out = mag_ref.copy()
        n_swapped = 0
        n_prc_sign_mismatch_pairs = 0
        cw = None
        if not sel["fallback"]:
            cw = self.codec.encode(h_bits)
            if sel["mode"] == "single":
                act = sel["active"]
                bits = cw ^ pi[act]
                g = mag_ref[act]
                g_flip = quantile_flip(g, K=sel["K"])
                mag_out[act] = np.where(bits == 0, g, g_flip)
                n_swapped = int(np.sum(bits == 1))
            else:
                pairs = sel["pairs"]
                j_idx, k_idx = pairs[:, 0], pairs[:, 1]
                bits = cw ^ pi[j_idx]
                a0, b0 = mag_ref[j_idx], mag_ref[k_idx]
                mag_out[j_idx] = np.where(bits == 1, b0, a0)
                mag_out[k_idx] = np.where(bits == 1, a0, b0)
                n_swapped = int(np.sum(bits == 1))
                n_prc_sign_mismatch_pairs = int(np.sum(sigma_written[j_idx] != sigma_written[k_idx]))

        w_ref = sigma_written * mag_ref
        w_wm = sigma_written * mag_out
        diff_w = w_wm - w_ref
        energy_l2_sq = float(np.sum(diff_w * diff_w))
        norm_ref_sq = float(np.sum(w_ref * w_ref))
        cos_w = float(np.dot(w_ref, w_wm) / (math.sqrt(norm_ref_sq * float(np.sum(w_wm * w_wm))) + 1e-12))

        if self.is_dct:
            z_ref = dct_to_latent(w_ref)
            z_wm = dct_to_latent(w_wm)
        else:
            z_ref = w_ref.reshape(4, 64, 64)
            z_wm = w_wm.reshape(4, 64, 64)

        ll_diff = haar_ll_2x2(z_wm) - haar_ll_2x2(z_ref)
        ll_leak_l2_sq = float(np.sum(ll_diff * ll_diff))
        ll_leak_frac = ll_leak_l2_sq / (energy_l2_sq + 1e-12)

        return {
            "z_ref": z_ref.astype(np.float32),
            "z_wm": z_wm.astype(np.float32),
            "cos_z": cos_w,
            "energy_l2_sq": energy_l2_sq,
            "norm_ref_sq": norm_ref_sq,
            "ll_leak_l2_sq": ll_leak_l2_sq,
            "ll_leak_frac": ll_leak_frac,
            "n_swapped": n_swapped,
            "n_prc_sign_mismatch_pairs": n_prc_sign_mismatch_pairs,
            "slot_sig": self.slot_signature(sel),
            "fallback": bool(sel["fallback"]),
            "cw": cw,
        }

    def extract_and_decode(
        self,
        z_hat_4x64x64: np.ndarray,
        index_hat: int,
        sigma_hat: np.ndarray,
        k_prng: bytes,
        return_llrs: bool = False,
    ) -> Dict[str, Any]:
        w_hat = latent_to_dct(z_hat_4x64x64) if self.is_dct else np.asarray(z_hat_4x64x64, dtype=np.float64).reshape(-1)
        mag_ref, pi, perm, pair_seed = keyed_mag_streams(index_hat, k_prng, d=16384)
        sel = self._select_slots(sigma_hat, mag_ref, perm, pair_seed)
        d = len(mag_ref)
        u = sigma_hat * w_hat

        a_bar = mag_ref.copy()
        spread_sq = np.zeros(d, dtype=np.float64)
        active_mask = np.zeros(d, dtype=bool)

        if not sel["fallback"]:
            if sel["mode"] == "single":
                act = sel["active"]
                active_mask[act] = True
                g = mag_ref[act]
                g_flip = quantile_flip(g, K=sel["K"])
                a_bar[act] = 0.5 * (g + g_flip)
                spread_sq[act] = (0.5 * (g - g_flip)) ** 2
            else:
                pairs = sel["pairs"]
                j_idx, k_idx = pairs[:, 0], pairs[:, 1]
                active_mask[j_idx] = True
                active_mask[k_idx] = True
                a0, b0 = mag_ref[j_idx], mag_ref[k_idx]
                m_p = 0.5 * (a0 + b0)
                d_p = 0.5 * (a0 - b0)
                a_bar[j_idx] = m_p
                a_bar[k_idx] = m_p
                spread_sq[j_idx] = d_p * d_p
                spread_sq[k_idx] = d_p * d_p

        alpha_hat = float(np.clip(np.sum(u * a_bar) / (np.sum(a_bar * a_bar) + 1e-12), 0.3, 3.0))
        resid_all = u - alpha_hat * a_bar
        nu2_hat = max(float(np.mean(resid_all * resid_all) - np.mean((alpha_hat * alpha_hat) * spread_sq)), 1e-4)
        snr_hat = alpha_hat / math.sqrt(nu2_hat)

        untouched_idx = np.flatnonzero(~active_mask)
        ref_stats = compute_2d_ref_stats(w_hat, sigma_hat, mag_ref, untouched_idx, perm, a_bar)

        diff_rho = 0.0
        nu2_diff_half = nu2_hat
        slot_sig = self.slot_signature(sel)
        if sel["fallback"]:
            return {
                "h_dec": None, "fallback": True, "slot_sig": slot_sig,
                "alpha_hat": alpha_hat, "nu_hat": math.sqrt(nu2_hat),
                "snr_hat": snr_hat, "diff_rho": 0.0, **ref_stats,
            }

        if sel["mode"] == "single":
            act = sel["active"]
            g = mag_ref[act]
            g_flip = quantile_flip(g, K=sel["K"])
            u_act = u[act]
            raw_llr = ((u_act - alpha_hat * g_flip) ** 2 - (u_act - alpha_hat * g) ** 2) / (2.0 * nu2_hat)
            llrs = np.where(pi[act] == 0, 1.0, -1.0) * raw_llr
        else:
            pairs = sel["pairs"]
            j_idx, k_idx = pairs[:, 0], pairs[:, 1]
            a0, b0 = mag_ref[j_idx], mag_ref[k_idx]
            r_j = resid_all[j_idx]
            r_k = resid_all[k_idx]
            diff_var = float(np.mean((r_j - r_k) ** 2) - (alpha_hat ** 2) * np.mean((a0 - b0) ** 2))
            nu2_diff_half = max(0.5 * diff_var, 1e-4)
            diff_rho = float(np.clip(1.0 - (nu2_diff_half / max(nu2_hat, 1e-4)), -0.95, 0.95))
            raw_llr = alpha_hat * (u[j_idx] - u[k_idx]) * (a0 - b0) / nu2_diff_half
            llrs = np.where(pi[j_idx] == 0, 1.0, -1.0) * raw_llr

        h_dec, pm = self.codec.decode(llrs)
        out = {
            "h_dec": h_dec, "fallback": False, "slot_sig": slot_sig,
            "alpha_hat": alpha_hat, "nu_hat": math.sqrt(nu2_hat),
            "snr_hat": snr_hat, "diff_rho": diff_rho,
            "nu_diff_half": math.sqrt(nu2_diff_half), **ref_stats,
        }
        if return_llrs:
            out["llrs"] = llrs
            out["sel"] = sel
            out["pi"] = pi
        return out


# ---------------------------------------------------------------------------
# Frozen Public Orthogonal Projections & Content Scorers
# ---------------------------------------------------------------------------
def make_public_ortho_proj(dim_in: int, k: int, tag: str) -> Tuple[np.ndarray, str]:
    """Public frozen orthogonal projection matrix (shared across cal50 and all confirm100 blocks)."""
    seed = int.from_bytes(hashlib.sha256(f"gateC|public_ortho_proj|v1|{tag}|{dim_in}|{k}".encode()).digest()[:16], "big")
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim_in, k)))
    q = np.ascontiguousarray(q, dtype=np.float64)
    digest = hashlib.sha256(q.tobytes()).hexdigest()
    return q, digest


def binarize_sscd(embs: np.ndarray, Q: np.ndarray) -> np.ndarray:
    e = np.asarray(embs, dtype=np.float64)
    if e.ndim == 1:
        e = e[None, :]
    return ((e @ Q) >= 0.0).astype(np.uint8)


def score_sscd_sym_and_asym(h_dec_u8: np.ndarray, query_emb: np.ndarray, Q: np.ndarray) -> Tuple[float, float, bool]:
    """
    Computes BOTH hard Hamming agreement S_sym and asymmetric continuous-to-binary score S_asym
    on the exact same normalized embedding & projection Q.
    Guards against zero-norm or nonfinite projected vectors (returns valid=False -> nonaccepting).
    """
    e = np.asarray(query_emb, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(e)):
        return float("-inf"), float("-inf"), False
    en = float(np.linalg.norm(e))
    if not math.isfinite(en) or en <= 1e-12:
        return float("-inf"), float("-inf"), False
    e = e / en
    proj = e @ Q
    if not np.all(np.isfinite(proj)):
        return float("-inf"), float("-inf"), False
    pn = float(np.linalg.norm(proj))
    if not math.isfinite(pn) or pn <= 1e-12:
        return float("-inf"), float("-inf"), False

    h_bits = np.asarray(h_dec_u8, dtype=np.uint8).reshape(-1)
    h_q = (proj >= 0.0).astype(np.uint8)
    s_sym = float(2.0 * np.mean(h_bits == h_q) - 1.0)
    h_pm = 2.0 * h_bits.astype(np.float64) - 1.0
    s_asym = float(np.dot(h_pm, proj) / (math.sqrt(float(len(h_bits))) * pn))
    if not (math.isfinite(s_sym) and math.isfinite(s_asym)):
        return float("-inf"), float("-inf"), False
    return s_sym, s_asym, True


def fit_tripwire_bit_weights(h_draft: np.ndarray, h_rel: np.ndarray) -> np.ndarray:
    """Exact Tripwire-WM Algorithm 3: p_j = clip((d_j + 0.5) / (N_fit + 1), 0.001, 0.499)."""
    hd = np.asarray(h_draft, dtype=np.uint8)
    hr = np.asarray(h_rel, dtype=np.uint8)
    assert hd.shape == hr.shape and hd.ndim == 2
    n_fit = hd.shape[0]
    d_j = np.sum(hd != hr, axis=0).astype(np.float64)
    p_j = np.clip((d_j + 0.5) / float(n_fit + 1), 0.001, 0.499)
    return p_j


def score_tripwire_weighted_llr(h_dec_u8: np.ndarray, h_query_u8: np.ndarray, p_j: np.ndarray) -> Tuple[float, float, bool]:
    """
    Tripwire-WM Eq. 3 weighted LLR score + unweighted hard Hamming agreement.
    """
    hd = np.asarray(h_dec_u8, dtype=np.uint8).reshape(-1)
    hq = np.asarray(h_query_u8, dtype=np.uint8).reshape(-1)
    pj = np.asarray(p_j, dtype=np.float64).reshape(-1)
    if len(hd) != len(hq) or len(hd) != len(pj) or not np.all(np.isfinite(pj)):
        return float("-inf"), float("-inf"), False
    eq = (hd == hq)
    w_match = np.log(2.0 * (1.0 - pj))
    w_diff = np.log(2.0 * pj)
    llr_score = float(np.sum(np.where(eq, w_match, w_diff)))
    s_sym = float(2.0 * np.mean(eq) - 1.0)
    if not math.isfinite(llr_score):
        return float("-inf"), float("-inf"), False
    return s_sym, llr_score, True


# ---------------------------------------------------------------------------
# ONE Unified Blind Verifier (Zero Ground Truth Input!) + Separate Post-Hoc Audit
# ---------------------------------------------------------------------------
def verify_sample_blind(
    z_hat_4x64x64: np.ndarray,
    gspp: BlindGSPP,
    ch: Optional[MagnitudeChannel],
    *,
    is_dct_carrier: bool,
    hash_mode: str,  # "none" | "sscd" | "dinov2_128"
    query_emb: Optional[np.ndarray] = None,
    query_bits: Optional[np.ndarray] = None,
    Q_proj: Optional[np.ndarray] = None,
    p_j: Optional[np.ndarray] = None,
    registry_embs: Optional[Dict[int, np.ndarray]] = None,
    veto_before_ecc: bool = True,
    ref_z1_th: float = 5.0,
    ref_torig_th: float = 2.0,
    thresholds_primary: Optional[Dict[str, float]] = None,
    thresholds_sym: Optional[Dict[str, float]] = None,
    thresholds_registry: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    100% blind verification for a SINGLE query image latent + query features.
    Receives ZERO ground-truth index, ZERO ground-truth signs, ZERO ground-truth hash!

    Verdict policy:
      1. Sign layer decode: if not detected -> Unwatermarked.
      2. Bare GS++ (ch is None): emits sign-layer decision (`sign_detected=True`), AND separately
         computes Single-Pass Registry score/verdict by looking up `registry_embs.get(index_hat)`
         (unknown index -> score=-inf -> Forged for registry).
      3. Magnitude channel (ch is not None):
         - Compute reference-field tamper flag:
             ref_tampered = (T_orig < ref_torig_th) if n_ref_stat == 0 else (Z1_all < ref_z1_th)
         - If `veto_before_ecc=True` (frozen headline AdjSwap & DCT-Shell arms):
             if ref_tampered -> immediate Forged (even if ECC passed!), with `veto_triggered=True`
             (and still records raw scores for exact calibration-cost accounting!).
         - Else if `h_dec is None` (ECC failed):
             Forged if ref_tampered else Unverified.
         - Else (ECC succeeded and not vetoed):
             Compute primary score (`S_asym` for SSCD; weighted LLR for `dinov2_128`) and `S_sym`
             on the same row. Nonfinite/zero-norm -> Forged. Compare against each frozen operating-point
             threshold to yield `Watermarked` vs `Forged`.
    """
    thresholds_primary = thresholds_primary or {}
    thresholds_sym = thresholds_sym or {}
    thresholds_registry = thresholds_registry or {}

    z_arr = np.asarray(z_hat_4x64x64, dtype=np.float64)
    if z_arr.size != 16384 or not np.all(np.isfinite(z_arr)):
        return {
            "sign_detected": False,
            "invalid_input": True,
            "index_hat": None,
            "prc_payload_hat": None,
            "slot_sig_hat": None,
            "h_dec": None,
            "gs_raw_match": 0,
            "gs_maj_match": 0,
            "bare_gspp_verdict": "Unwatermarked",
            "registry_score": float("-inf"),
            "registry_verdicts": {k: "Unwatermarked" for k in thresholds_registry},
            "ecc_decoded": False,
            "ref_tampered": False,
            "veto_triggered": False,
            "score_primary_raw": float("-inf"),
            "score_primary_eff": float("-inf"),
            "score_sym_raw": float("-inf"),
            "score_sym_eff": float("-inf"),
            "verdicts_primary": {k: "Unwatermarked" for k in thresholds_primary},
            "verdicts_sym": {k: "Unwatermarked" for k in thresholds_sym},
        }

    w_hat = latent_to_dct(z_arr) if is_dct_carrier else z_arr.reshape(-1)
    gdec = gspp.decode_blind(w_hat)

    if not gdec["detected"]:
        return {
            "sign_detected": False,
            "invalid_input": False,
            "index_hat": None,
            "prc_payload_hat": None,
            "slot_sig_hat": None,
            "h_dec": None,
            "gs_raw_match": int(gdec["gs_raw_match"]),
            "gs_maj_match": int(gdec["gs_maj_match"]),
            "bare_gspp_verdict": "Unwatermarked",
            "registry_score": float("-inf"),
            "registry_verdicts": {k: "Unwatermarked" for k in thresholds_registry},
            "ecc_decoded": False,
            "ref_tampered": False,
            "veto_triggered": False,
            "score_primary_raw": float("-inf"),
            "score_primary_eff": float("-inf"),
            "score_sym_raw": float("-inf"),
            "score_sym_eff": float("-inf"),
            "verdicts_primary": {k: "Unwatermarked" for k in thresholds_primary},
            "verdicts_sym": {k: "Unwatermarked" for k in thresholds_sym},
        }

    ih = int(gdec["index_hat"])
    # Single-Pass Registry lookup keyed strictly by decoded index `ih`
    reg_score = float("-inf")
    reg_hit = False
    if registry_embs is not None and query_emb is not None and ih in registry_embs:
        qe = np.asarray(query_emb, dtype=np.float64).reshape(-1)
        re = np.asarray(registry_embs[ih], dtype=np.float64).reshape(-1)
        if np.all(np.isfinite(qe)) and np.all(np.isfinite(re)):
            qn, rn = float(np.linalg.norm(qe)), float(np.linalg.norm(re))
            if qn > 1e-12 and rn > 1e-12:
                reg_score = float(np.dot(qe / qn, re / rn))
                reg_hit = math.isfinite(reg_score)

    reg_verdicts = {
        k: ("Watermarked" if (reg_hit and reg_score >= float(th)) else "Forged")
        for k, th in thresholds_registry.items()
    }

    if ch is None:
        return {
            "sign_detected": True,
            "invalid_input": False,
            "index_hat": ih,
            "prc_payload_hat": gdec["prc_payload_hat"],
            "sigma_hat": gdec["sigma_hat"],
            "slot_sig_hat": None,
            "h_dec": None,
            "gs_raw_match": int(gdec["gs_raw_match"]),
            "gs_maj_match": int(gdec["gs_maj_match"]),
            "bare_gspp_verdict": "Watermarked",
            "registry_index_known": bool(registry_embs is not None and ih in registry_embs),
            "registry_score": reg_score,
            "registry_verdicts": reg_verdicts,
            "ecc_decoded": False,
            "ref_tampered": False,
            "veto_triggered": False,
            "score_primary_raw": reg_score,
            "score_primary_eff": reg_score,
            "score_sym_raw": reg_score,
            "score_sym_eff": reg_score,
            "verdicts_primary": reg_verdicts,
            "verdicts_sym": reg_verdicts,
        }

    # Magnitude channel extraction & decode
    cdec = ch.extract_and_decode(z_arr, ih, gdec["sigma_hat"], gspp.k_prng)
    ref_tampered = bool(
        (cdec["T_orig"] < ref_torig_th) if cdec["n_ref_stat"] == 0 else (cdec["Z1_all"] < ref_z1_th)
    )
    ecc_decoded = cdec["h_dec"] is not None

    # Compute raw content scores whenever ECC decoded (for calibration-cost diagnostics even if vetoed)
    s_sym_raw = float("-inf")
    s_prim_raw = float("-inf")
    score_valid = False
    if ecc_decoded:
        if hash_mode == "sscd":
            assert Q_proj is not None and query_emb is not None
            s_sym_raw, s_prim_raw, score_valid = score_sscd_sym_and_asym(cdec["h_dec"], query_emb, Q_proj)
        elif hash_mode == "dinov2_128":
            assert p_j is not None and query_bits is not None
            s_sym_raw, s_prim_raw, score_valid = score_tripwire_weighted_llr(cdec["h_dec"], query_bits, p_j)
        else:
            raise ValueError(f"Unsupported hash_mode={hash_mode}")

    veto_triggered = bool(veto_before_ecc and ref_tampered)
    eligible = bool(ecc_decoded and score_valid and (not veto_triggered))
    s_prim_eff = s_prim_raw if eligible else float("-inf")
    s_sym_eff = s_sym_raw if eligible else float("-inf")

    def _decide(score_val: float, th_map: Dict[str, float]) -> Dict[str, str]:
        out_v = {}
        for name, th in th_map.items():
            if veto_triggered:
                out_v[name] = "Forged"
            elif not ecc_decoded:
                out_v[name] = "Forged" if ref_tampered else "Unverified"
            elif not score_valid:
                out_v[name] = "Forged"
            else:
                out_v[name] = "Watermarked" if score_val >= float(th) else "Forged"
        return out_v

    return {
        "sign_detected": True,
        "invalid_input": False,
        "index_hat": ih,
        "prc_payload_hat": gdec["prc_payload_hat"],
        "sigma_hat": gdec["sigma_hat"],
        "slot_sig_hat": cdec["slot_sig"],
        "h_dec": cdec["h_dec"],
        "gs_raw_match": int(gdec["gs_raw_match"]),
        "gs_maj_match": int(gdec["gs_maj_match"]),
        "bare_gspp_verdict": "Watermarked",
        "registry_index_known": bool(registry_embs is not None and ih in registry_embs),
        "registry_score": reg_score,
        "registry_verdicts": reg_verdicts,
        "ecc_decoded": ecc_decoded,
        "fallback": bool(cdec["fallback"]),
        "snr_hat": float(cdec["snr_hat"]),
        "diff_rho": float(cdec["diff_rho"]),
        "T_orig": float(cdec["T_orig"]),
        "T_pos": float(cdec["T_pos"]),
        "Z1_all": float(cdec["Z1_all"]),
        "Z2_all": float(cdec["Z2_all"]),
        "Z1_pos": float(cdec["Z1_pos"]),
        "Z2_pos": float(cdec["Z2_pos"]),
        "n_ref_stat": int(cdec["n_ref_stat"]),
        "ref_tampered": ref_tampered,
        "veto_triggered": veto_triggered,
        "score_valid": score_valid,
        "eligible_for_accept": eligible,
        "score_primary_raw": s_prim_raw,
        "score_primary_eff": s_prim_eff,
        "score_sym_raw": s_sym_raw,
        "score_sym_eff": s_sym_eff,
        "verdicts_primary": _decide(s_prim_raw, thresholds_primary),
        "verdicts_sym": _decide(s_sym_raw, thresholds_sym),
    }


def audit_verification_row(
    vres: Dict[str, Any],
    *,
    true_index: Optional[int] = None,
    true_prc_payload: Optional[np.ndarray] = None,
    true_sigma_written: Optional[np.ndarray] = None,
    true_slot_sig: Optional[str] = None,
    true_h_bits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Post-hoc ground-truth audit pass (strictly separated from blind verifier)."""
    det = bool(vres["sign_detected"])
    exact_idx = bool(det and true_index is not None and vres["index_hat"] == true_index)
    prc_word_exact = bool(
        det and true_prc_payload is not None and vres.get("prc_payload_hat") is not None
        and np.array_equal(vres["prc_payload_hat"], true_prc_payload)
    )
    sign_agree_written = (
        float(np.mean(vres["sigma_hat"] == true_sigma_written))
        if (det and true_sigma_written is not None and vres.get("sigma_hat") is not None)
        else None
    )
    slot_sync_exact = bool(
        det and true_slot_sig is not None and vres.get("slot_sig_hat") == true_slot_sig
    )
    ecc_exact = bool(
        vres["ecc_decoded"] and true_h_bits is not None and vres.get("h_dec") is not None
        and np.array_equal(vres["h_dec"], true_h_bits)
    )
    ecc_wrong = bool(vres["ecc_decoded"] and not ecc_exact)
    return {
        "exact_idx": exact_idx,
        "wrong_idx": bool(det and true_index is not None and not exact_idx),
        "prc_word_exact": prc_word_exact,
        "sign_agree_written": sign_agree_written,
        "slot_sync_exact": slot_sync_exact,
        "ecc_exact": ecc_exact,
        "ecc_wrong": ecc_wrong,
    }


def calibrate_unconditional_threshold(scores_eff: List[float], target_tpr: float) -> Dict[str, Any]:
    """
    Calibrates exact unconditional operating-point threshold on N calibration attempts.
    Ineligible attempts MUST already carry score = -inf.
    For N=50:
      - target_tpr=0.94 -> rank k=47 (47th highest score)
      - target_tpr=0.90 -> rank k=45 (45th highest score)
    Marks infeasible if fewer than k finite scores exist; records exact realized acceptance after ties.
    """
    arr = np.asarray(scores_eff, dtype=np.float64)
    N = len(arr)
    req_accepts = int(round(target_tpr * N))
    finite_mask = np.isfinite(arr)
    n_finite = int(np.sum(finite_mask))
    if n_finite < req_accepts or req_accepts <= 0:
        return {
            "feasible": False,
            "target_tpr": target_tpr,
            "n_total": N,
            "n_eligible": n_finite,
            "req_accepts": req_accepts,
            "threshold": None,
            "realized_accepts": n_finite,
            "realized_tpr": float(n_finite / max(N, 1)),
            "tied_at_threshold": 0,
        }
    sorted_desc = np.sort(arr[finite_mask])[::-1]
    th = float(sorted_desc[req_accepts - 1])
    realized = int(np.sum(arr >= th))
    tied = int(np.sum(arr == th))
    return {
        "feasible": True,
        "target_tpr": target_tpr,
        "n_total": N,
        "n_eligible": n_finite,
        "req_accepts": req_accepts,
        "threshold": th,
        "realized_accepts": realized,
        "realized_tpr": float(realized / N),
        "tied_at_threshold": tied,
    }


# ---------------------------------------------------------------------------
# Comprehensive Self-Test (All Verdict Branches + GF(2) Parity Widths 63..127)
# ---------------------------------------------------------------------------
def run_unit_tests():
    print("=== Gate C Core Unit Tests ===", flush=True)
    rng = np.random.default_rng(20261203)

    # 1. GF(2) fast uint64 solver parity across widths 63, 64, 65, 68, 127 (noisy inconsistent + rank-deficient)
    for k in [63, 64, 65, 68, 127]:
        n = 512
        for trial in range(5):
            G = rng.integers(0, 2, size=(n, k), dtype=np.uint8)
            x_noisy = rng.integers(0, 2, size=n, dtype=np.uint8)
            G_gf = GF(G)
            top = _boolean_row_reduce_ref(G_gf)
            ref = None if top is None else np.array(np.linalg.solve(G_gf[top], GF(x_noisy[top])), dtype=np.uint8)
            fast = gf2_row_reduce_and_solve_fast(G, x_noisy)
            if ref is None:
                assert fast is None
            else:
                assert fast is not None and np.array_equal(ref, fast), f"GF2 mismatch k={k}"
        # Rank-deficient case
        G_def = rng.integers(0, 2, size=(n, k), dtype=np.uint8)
        G_def[:, k - 1] = G_def[:, 0] ^ G_def[:, 1]
        assert _boolean_row_reduce_ref(GF(G_def)) is None
        assert gf2_row_reduce_and_solve_fast(G_def, rng.integers(0, 2, size=n, dtype=np.uint8)) is None
    print("  [PASS] GF(2) uint64 parity across k={63,64,65,68,127} (noisy + rank-deficient)")

    # 2. BlindGSPP post-BP parity (fast vs galois) + full-word recovery
    gspp_fast = BlindGSPP.keygen_fresh("unit_test_block_0", secret_entropy=b"A" * 32)
    gspp_ref = BlindGSPP(gspp_fast._key_dict, use_fast_gf2=False)
    for idx in [0, 7, 1023]:
        sw, sn, pay = gspp_fast.encode_signs(idx, rng)
        z = (sw * np.abs(rng.standard_normal(16384))) + rng.normal(0.0, 0.7, size=16384)
        d_fast = gspp_fast.decode_blind(z, return_debug=True)
        d_ref = gspp_ref.decode_blind(z, return_debug=True)
        assert d_fast["detected"] == d_ref["detected"] == True
        assert d_fast["index_hat"] == d_ref["index_hat"] == idx
        assert np.array_equal(d_fast["prc_payload_hat"], pay)
        assert np.array_equal(d_fast["prc_payload_hat"], d_ref["prc_payload_hat"])
        assert np.array_equal(d_fast["sigma_hat"], sn)
    # Also test pure noise parity
    for _ in range(5):
        z_null = rng.standard_normal(16384)
        d_fast = gspp_fast.decode_blind(z_null, return_debug=True)
        d_ref = gspp_ref.decode_blind(z_null, return_debug=True)
        assert d_fast["detected"] == d_ref["detected"] == False
        assert np.array_equal(d_fast.get("rec_u8", np.array([])), d_ref.get("rec_u8", np.array([])))
    print("  [PASS] BlindGSPP post-BP parity (fast vs galois) + full-word recovery")

    # 3. Exact Haar-LL invariance check on AdjSwap vs FarSwap + energy identity
    ch_adj = MagnitudeChannel("adjswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00)
    ch_far = MagnitudeChannel("farswap", M=1024, msg_bits=64, gap_lo_q=0.70, gap_hi_q=1.00)
    Q64, _ = make_public_ortho_proj(512, 64, "sscd_64")
    e0 = rng.standard_normal(512); e0 /= np.linalg.norm(e0)
    h0 = binarize_sscd(e0, Q64)[0]
    sw, sn, pay = gspp_fast.encode_signs(5, rng)
    emb_adj = ch_adj.embed(5, gspp_fast.k_prng, sw, sn, h0)
    emb_far = ch_far.embed(5, gspp_fast.k_prng, sw, sn, h0)
    # Verify exact energy identity ||z'-z||^2 = 2||z||^2(1 - cos) for pure swaps (norm preserved!)
    lhs = emb_adj["energy_l2_sq"]
    rhs = 2.0 * emb_adj["norm_ref_sq"] * (1.0 - emb_adj["cos_z"])
    assert abs(lhs - rhs) < 1e-6, f"Energy identity diff: {lhs} vs {rhs}"
    assert emb_adj["ll_leak_frac"] < 0.05 and emb_far["ll_leak_frac"] > 0.15
    print(f"  [PASS] Energy identity exact; Haar-LL leak frac AdjSwap={emb_adj['ll_leak_frac']:.4f} vs FarSwap={emb_far['ll_leak_frac']:.4f}")

    # 4. Unified verifier branch tests (Watermarked, Forged content, Forged veto-despite-valid-CRC,
    #    Unverified, Unwatermarked, wrong decoded index, unknown registry index, zero-norm/NaN)
    th_p = {"t94": 0.40}
    th_s = {"t94": 0.40}
    th_r = {"t94": 0.40}
    reg_db = {5: e0}

    # 4a. Genuine Watermarked
    v_wm = verify_sample_blind(
        emb_adj["z_wm"], gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e0, Q_proj=Q64, registry_embs=reg_db, veto_before_ecc=True,
        thresholds_primary=th_p, thresholds_sym=th_s, thresholds_registry=th_r,
    )
    assert v_wm["verdicts_primary"]["t94"] == "Watermarked" and v_wm["verdicts_sym"]["t94"] == "Watermarked"
    assert not v_wm["veto_triggered"]

    # 4b. Content mismatch -> Forged
    e_other = -e0
    v_fg = verify_sample_blind(
        emb_adj["z_wm"], gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e_other, Q_proj=Q64, registry_embs=reg_db, veto_before_ecc=True,
        thresholds_primary=th_p, thresholds_sym=th_s, thresholds_registry=th_r,
    )
    assert v_fg["verdicts_primary"]["t94"] == "Forged" and v_fg["ecc_decoded"]

    # 4c. Valid CRC + LOW Z1 -> MUST be vetoed as Forged (even though query_emb == e0!)
    # Construct a latent keeping exact active pair mags (so ECC passes) while scrubbing untouched ref mags!
    mag_ref, pi, perm, pair_seed = keyed_mag_streams(5, gspp_fast.k_prng, d=16384)
    sel = ch_adj._select_slots(sn, mag_ref, perm, pair_seed)
    act_mask = np.zeros(16384, dtype=bool)
    act_mask[sel["pairs"][:, 0]] = True
    act_mask[sel["pairs"][:, 1]] = True
    z_hybrid_tamper = emb_adj["z_wm"].astype(np.float64).reshape(-1).copy()
    z_hybrid_tamper[~act_mask] = sw[~act_mask] * np.abs(rng.standard_normal(int(np.sum(~act_mask))))
    v_veto = verify_sample_blind(
        z_hybrid_tamper.reshape(4, 64, 64), gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e0, Q_proj=Q64, registry_embs=reg_db, veto_before_ecc=True,
        thresholds_primary=th_p, thresholds_sym=th_s, thresholds_registry=th_r,
    )
    assert v_veto["ecc_decoded"] and v_veto["Z1_all"] < 5.0 and v_veto["veto_triggered"]
    assert v_veto["verdicts_primary"]["t94"] == "Forged" and not v_veto["eligible_for_accept"]

    # 4d. Zero-norm / NaN embedding -> Forged (nonaccepting)
    v_zero = verify_sample_blind(
        emb_adj["z_wm"], gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=np.zeros(512), Q_proj=Q64, registry_embs=reg_db, veto_before_ecc=True,
        thresholds_primary=th_p, thresholds_sym=th_s, thresholds_registry=th_r,
    )
    assert v_zero["verdicts_primary"]["t94"] == "Forged" and not v_zero["score_valid"]

    # 4e. Unknown registry index on bare GS++
    sw9, sn9, _ = gspp_fast.encode_signs(999, rng)
    z9 = (sw9 * np.abs(rng.standard_normal(16384))).reshape(4, 64, 64)
    v_unk = verify_sample_blind(
        z9, gspp_fast, None, is_dct_carrier=False, hash_mode="none",
        query_emb=e0, registry_embs=reg_db, thresholds_registry=th_r,
    )
    assert v_unk["sign_detected"] and v_unk["bare_gspp_verdict"] == "Watermarked"
    assert not v_unk["registry_index_known"] and v_unk["registry_verdicts"]["t94"] == "Forged"

    # 4f. Unwatermarked + invalid NaN latent
    v_unw = verify_sample_blind(
        rng.standard_normal((4, 64, 64)), gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e0, Q_proj=Q64, thresholds_primary=th_p, thresholds_sym=th_s,
    )
    assert v_unw["verdicts_primary"]["t94"] == "Unwatermarked"
    z_nan = emb_adj["z_wm"].copy(); z_nan[0, 0, 0] = np.nan
    v_nan = verify_sample_blind(
        z_nan, gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e0, Q_proj=Q64, thresholds_primary=th_p, thresholds_sym=th_s,
    )
    assert v_nan["invalid_input"] and v_nan["verdicts_primary"]["t94"] == "Unwatermarked"

    # 4g. Unverified (ECC fails, Z1 high — corrupt only active pair slots!)
    z_act_corrupt = emb_adj["z_wm"].astype(np.float64).reshape(-1).copy()
    z_act_corrupt[act_mask] = sw[act_mask] * np.abs(rng.standard_normal(int(np.sum(act_mask))))
    v_unv = verify_sample_blind(
        z_act_corrupt.reshape(4, 64, 64), gspp_fast, ch_adj, is_dct_carrier=False, hash_mode="sscd",
        query_emb=e0, Q_proj=Q64, thresholds_primary=th_p, thresholds_sym=th_s, veto_before_ecc=True,
    )
    assert v_unv["sign_detected"] and (not v_unv["ecc_decoded"]) and v_unv["Z1_all"] > 10.0
    assert v_unv["verdicts_primary"]["t94"] == "Unverified"

    # 4h. Calibrator check with ineligible -inf entries
    cal_ok = calibrate_unconditional_threshold([float("-inf")] * 3 + list(np.linspace(0.5, 0.9, 47)), 0.94)
    assert cal_ok["feasible"] and cal_ok["realized_accepts"] == 47
    cal_inf = calibrate_unconditional_threshold([float("-inf")] * 4 + list(np.linspace(0.5, 0.9, 46)), 0.94)
    assert not cal_inf["feasible"]

    print("  [PASS] All 8 unified verifier branches & unconditional calibrator verified!")


if __name__ == "__main__":
    run_unit_tests()
