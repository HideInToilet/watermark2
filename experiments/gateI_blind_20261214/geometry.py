"""Blind residual measurements. All directions are independent of the class labels."""
import numpy as np

OLD = (0, 5, 15, 30, 45, 50)
NEW = (37, 10, 22, 47)
TIMES = tuple(sorted(OLD + NEW))
BANDS = ((40, 56), (56, 72))
RADIUS = np.tile(np.hypot(*np.indices((64, 64))).ravel(), 4)
REPEATS = 512
SEED = 202612140
FLOOR = 1e-6


class Degenerate(ValueError):
    """No stable residual is available for this comparison."""


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(n).all():
        raise ValueError("Nonfinite norm")
    if (n <= 1e-14).any():
        raise Degenerate("Empty vector")
    return x / n


def history(states):
    _, s, v = np.linalg.svd(unit(states), full_matrices=False)
    if len(s) != len(states) or s[-1] <= s[0]*1e-10:
        raise Degenerate("Deficient history")
    return v, float(s[-1]/s[0])


def residual(x, basis):
    a = unit(x)
    for _ in range(2):
        a = a - (a @ basis.T) @ basis
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(n).all():
        raise ValueError("Nonfinite projection")
    if (n < FLOOR).any():
        raise Degenerate("Unstable projection")
    return a/n, n[..., 0]


def frame(x, basis):
    directions, lengths = [], []
    for v in x:
        d, n = residual(v, basis)
        directions.append(d)
        lengths.append(n)
        basis = np.vstack((basis, d))
    error = np.max(np.abs(basis @ basis.T - np.eye(len(basis))))
    if error > 1e-9:
        raise ValueError("Frame lost orthogonality")
    return np.array(directions), np.array(lengths), float(error)


def bank(j, n, repeats=REPEATS):
    rng = np.random.Generator(np.random.PCG64(SEED+j))
    return unit(rng.standard_normal((repeats, len(NEW), n)))


def controls(raw, basis, ref):
    # Project the same raw Gaussian frames for every image. Batch over replicates.
    n, r, width = raw.shape
    a = raw.reshape(-1, width)
    a = a - (a @ basis.T) @ basis
    a -= (a @ basis.T) @ basis
    a = a.reshape(n, r, width)
    for j in range(r):
        v = a[:, j, :]
        for _ in range(2):
            for k in range(j):
                prev = a[:, k, :]
                v -= np.einsum("ij,ij->i", v, prev)[:, None]*prev
        norm = np.linalg.norm(v, axis=1)
        if (norm < FLOOR).any() or not np.isfinite(norm).all():
            raise Degenerate("Unstable control")
        v /= norm[:, None]
    return (a.reshape(-1, width) @ ref).reshape(n, r)


def split(core, channel, key, v):
    """Use only the decoder output and the verification key."""
    idx, signs, bits = v["index_hat"], v["sigma_hat"], v["h_dec"]
    pair = channel.embed(idx, key.k_prng, signs, signs, bits)
    g, mask, _, _ = core.keyed_mag_streams(idx, key.k_prng, d=16384)
    flip = core.quantile_flip(g, K=1)
    mid = signs*(g+flip)/2
    code = signs*(1.-2.*(pair["cw"] ^ mask))*(g-flip)/2
    full = pair["z_wm"].reshape(-1)
    if not np.array_equal((mid+code).astype(np.float32), full):
        raise ValueError("Blind decomposition mismatch")
    return [core.latent_to_dct(t) for t in (full, mid, code)]


def measure(states, templates, banks):
    z, k = np.asarray(states, float), np.asarray(templates, float)
    if z.shape != (len(TIMES), 16384) or k.shape != (3, 16384):
        raise ValueError("Input shape")
    if not np.isfinite(z).all() or not np.isfinite(k).all():
        raise ValueError("Nonfinite inputs")
    groups = {name: [] for name in ("full", "mid", "code", "geometry", "endpoint")}
    stats, random = [], []
    for j, (lo, hi) in enumerate(BANDS):
        use = (RADIUS >= lo) & (RADIUS < hi)
        path = dict(zip(TIMES, z[:, use]))
        b, ratio = history(np.array([path[t] for t in OLD]))
        q = int(use.sum())-len(b)
        inputs = np.array([path[t] for t in NEW])
        d, lengths, error = frame(inputs, b)
        f, m, c = k[:, use]
        rf, nf = residual(f, b)
        rm, nm = residual(m, b)
        rc, nc = residual(c, b)
        bm = np.vstack((b, rm))
        dc, lc, err_c = frame(inputs, bm)
        ac, na = residual(c, bm)
        phase = np.pi*(RADIUS[use]-lo)/(hi-lo)
        filtered = np.cos(np.arange(1, 5)[:, None]*phase)*path[50]
        de, le, err_e = frame(filtered, b)
        components = (d @ rm)*nm*np.linalg.norm(m)+(d @ rc)*nc*np.linalg.norm(c)
        mismatch = float(np.max(np.abs(components - (d @ rf)*nf*np.linalg.norm(f))))
        if mismatch > 1e-5:
            raise ValueError("Projected decomposition mismatch")
        for name, values in (("full", (d @ rf)*np.sqrt(q)), ("mid", (d @ rm)*np.sqrt(q)),
                             ("code", (dc @ ac)*np.sqrt(q-1)), ("geometry", lengths),
                             ("endpoint", (de @ rf)*np.sqrt(q))):
            groups[name].extend(values.tolist())
        random.append(np.sqrt(q)*controls(banks[j], b, rf))
        stats.append(dict(q=q, singular_ratio=ratio, frame_error=max(error, err_c, err_e),
                          smallest=float(min(lengths.min(), lc.min(), le.min(), nf, nm, nc, na)),
                          split_error=mismatch, component_mid=(d @ rm*nm*np.linalg.norm(m)).tolist(),
                          component_code=(d @ rc*nc*np.linalg.norm(c)).tolist()))
    return dict(features=groups, diagnostics=stats, random=np.hstack(random).round(10).tolist())
